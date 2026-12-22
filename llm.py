"""Send a chat request down the LLM chain (NVIDIA, Google Gemini) and return the first valid answer.

complete() returns the whole answer; stream_complete() yields it as it arrives (see its docstring).

Single process, single user. Not built (add if multiple workers or paid models):
Redis-shared cooldowns, a circuit breaker, concurrency caps, spend caps.
"""

import argparse
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import openai

from ingest import load_env_file

ENV_PATH = Path(__file__).resolve().parent / ".env"

PROVIDERS = {
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "google": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
}
# minimaxai/minimax-m3.1-flash removed Dec 21: timed out (60 s) on every --ping that day, costing ~2 min per fallback.
DEFAULT_CHAIN = [
    ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    ("google", "gemini-4-hydrogen"),
    ("google", "gemini-3.8-flash"),
    ("google", "gemini-3.5-flash-lite"),
]
# From NVIDIA's request samples. Merged per model; never overrides model/messages/max_tokens/timeout.
MODEL_PARAMS = {
    "nvidia/nemotron-3.5-super-vl-120b-a12b": {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
}
CHAIN_ENV = "LLM_CHAIN"  # optional override: "provider:model,provider:model"

MAX_TOKENS = 8192  # reasoning models: thinking shares the output budget; 4096 cut answers off
REQUEST_TIMEOUT_SECONDS = 60
NVIDIA_MIN_INTERVAL_SECONDS = 1.6  # stays under NVIDIA's 40/min (may be account-wide)
RETRY_JITTER_SECONDS = (1.0, 1.5)
RATE_LIMIT_COOLDOWN_SECONDS = 60  # when a 429 has no usable Retry-After
RETIRED_COOLDOWN_SECONDS = 6 * 60 * 60  # 404 / 410: free model ids get retired without notice
BAD_KEY_COOLDOWN_SECONDS = 24 * 60 * 60  # 401 / 403
RETIRED_STATUSES = (404, 410)
BAD_KEY_STATUSES = (401, 403)
TIMEOUT_STATUS = 408
SERVER_ERROR_MIN = 500
MAX_TRIES_TRANSIENT = 2  # first try + one retry on 408 / 5xx / connection errors
ALLOWED_ROLES = ("user", "assistant")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
STREAM_OPTIONS = {"include_usage": True}  # token counts arrive in a last chunk; None = do not send stream_options
PING_SYSTEM = "You are a test."
PING_USER = "Reply with exactly: OK"
PING_PREVIEW_CHARS = 40
MS_PER_SECOND = 1000
# Both errors subclass RuntimeError, so callers that catch RuntimeError keep working; the eval matches the prefix.
NO_MODEL_CONFIGURED_MESSAGE = "no LLM configured: set NVIDIA_API_KEY and/or GEMINI_API_KEY in .env"
ALL_MODELS_FAILED_PREFIX = "All models failed: "

log = logging.getLogger("llm")

_env_loaded = False
_clients: dict[str, openai.OpenAI] = {}
_blocked_until: dict[tuple[str, str], float] = {}  # (provider, model) -> unix time
_skip_logged: set[str] = set()
_last_nvidia_call = 0.0  # time.monotonic() of the last nvidia request
_nvidia_slot_lock = threading.Lock()  # threads (app sessions, parallel eval grading) share the pacing


@dataclass(frozen=True)
class StreamReset:
    """Yielded by stream_complete(): the text yielded so far failed (reason) and must be taken off the screen."""

    reason: str


class FirstTextTimeout(Exception):
    """A stream sent no answer text (only reasoning, or nothing) within the request timeout."""


class NoModelConfigured(RuntimeError):
    """No provider in the chain has an API key (retrying will not help)."""


class AllModelsFailed(RuntimeError):
    """Every chain model failed or is cooling down; the message lists each model's reason."""


def _load_env() -> None:
    global _env_loaded
    if not _env_loaded:
        load_env_file(ENV_PATH)
        _env_loaded = True


def _api_key(provider: str) -> str | None:
    _load_env()
    key = os.environ.get(PROVIDERS[provider][1], "").strip()
    if not key and provider not in _skip_logged:
        log.warning("%s not set, skipping %s", PROVIDERS[provider][1], provider)
        _skip_logged.add(provider)
    return key or None


def parse_chain(spec: str) -> list[tuple[str, str]]:
    chain = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"{CHAIN_ENV} entry {item!r} must be provider:model")
        provider, model = item.split(":", 1)  # first ":" only; model ids contain "/"
        provider, model = provider.strip(), model.strip()
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r} in {CHAIN_ENV}; known: {', '.join(PROVIDERS)}")
        if not model:
            raise ValueError(f"{CHAIN_ENV} entry {item!r} has no model")
        chain.append((provider, model))
    if not chain:
        raise ValueError(f"{CHAIN_ENV} is set but lists no models")
    return chain


def get_chain() -> list[tuple[str, str]]:
    _load_env()
    spec = os.environ.get(CHAIN_ENV, "").strip()
    return parse_chain(spec) if spec else list(DEFAULT_CHAIN)


def _client(provider: str, api_key: str) -> openai.OpenAI:
    if provider not in _clients:
        _clients[provider] = openai.OpenAI(
            base_url=PROVIDERS[provider][0],
            api_key=api_key,
            max_retries=0,  # SDK retries would stack with our failover and burn free-tier quota
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    return _clients[provider]


def _wait_for_nvidia_slot() -> None:
    global _last_nvidia_call
    with _nvidia_slot_lock:
        wait = NVIDIA_MIN_INTERVAL_SECONDS - (time.monotonic() - _last_nvidia_call)
        if wait > 0:
            time.sleep(wait)
        _last_nvidia_call = time.monotonic()


def _check_messages(messages: list[dict]) -> None:
    for index, message in enumerate(messages):
        if message.get("role") not in ALLOWED_ROLES:
            raise TypeError(f"message {index} role must be one of {ALLOWED_ROLES}, got {message.get('role')!r}")
        if not isinstance(message.get("content"), str):
            raise TypeError(f"message {index} content must be a string")


def _strip_reasoning(message) -> tuple[str, str | None]:
    """Return (content without reasoning, where reasoning appeared: 'field', 'think_tags' or None)."""
    source = None
    if getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None):
        source = "field"  # separate reasoning field: ignored
    content = message.content or ""
    if THINK_BLOCK_RE.search(content):
        content = THINK_BLOCK_RE.sub("", content)
        source = source or "think_tags"
    if THINK_OPEN in content:
        # unclosed <think>: everything after it is reasoning that was cut off
        content = content[: content.index(THINK_OPEN)]
        source = source or "think_tags"
    return content.strip(), source


def _require_key(provider: str) -> str:
    api_key = _api_key(provider)
    if api_key is None:
        raise RuntimeError(f"{PROVIDERS[provider][1]} not set")
    return api_key


def _build_request(model: str, system: str, messages: list[dict], max_tokens: int, timeout_seconds: float) -> dict:
    return {
        **MODEL_PARAMS.get(model, {}),
        "model": model,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_tokens": max_tokens,
        "timeout": timeout_seconds,  # per request; overrides the client's default
    }


def _call_model_detailed(
    provider: str,
    model: str,
    system: str,
    messages: list[dict],
    max_tokens: int,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
) -> tuple[dict, str | None]:
    _check_messages(messages)
    api_key = _require_key(provider)
    request = _build_request(model, system, messages, max_tokens, timeout_seconds)
    if provider == "nvidia":
        _wait_for_nvidia_slot()
    started = time.perf_counter()
    completion = _client(provider, api_key).chat.completions.create(**request)
    latency_ms = (time.perf_counter() - started) * MS_PER_SECOND
    if not completion.choices:
        raise ValueError("no choices")
    choice = completion.choices[0]
    content, reasoning_source = _strip_reasoning(choice.message)
    usage = completion.usage
    result = {
        "content": content,
        "reasoning_present": reasoning_source is not None,
        "finish_reason": choice.finish_reason,
        "provider": provider,
        "model": model,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "latency_ms": latency_ms,
    }
    return result, reasoning_source


def call_model(
    provider: str,
    model: str,
    system: str,
    messages: list[dict],
    max_tokens: int,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
) -> dict:
    """One request to one model, no failover. messages: user/assistant turns only."""
    return _call_model_detailed(provider, model, system, messages, max_tokens, timeout_seconds)[0]


def _retry_after_seconds(error: openai.APIStatusError) -> float:
    value = error.response.headers.get("retry-after") if error.response is not None else None
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        return RATE_LIMIT_COOLDOWN_SECONDS


def _log_attempt(
    provider: str,
    model: str,
    status: str,
    latency_ms: float,
    result: dict | None = None,
    ttft_ms: float | None = None,
) -> None:
    """One line per request: provider, model, status, latency, tokens; streams add time to first text."""
    line = "provider=%s model=%s status=%s latency_ms=%.0f input_tokens=%s output_tokens=%s"
    values = [
        provider,
        model,
        status,
        latency_ms,
        result["input_tokens"] if result else None,
        result["output_tokens"] if result else None,
    ]
    if ttft_ms is not None:
        line += " ttft_ms=%.0f"
        values.append(ttft_ms)
    log.info(line, *values)


def _builtin_invalid_reason(result: dict) -> str | None:
    if not result["content"]:
        return "invalid_output(empty)"
    if result["finish_reason"] == "length":
        return "invalid_output(length)"
    return None


def _handle_error(provider: str, model: str, error: Exception, started: float) -> tuple[str, bool]:
    """Log a failed request and set any cooldown. Return (failure reason, worth one retry on this model)."""
    latency_ms = (time.perf_counter() - started) * MS_PER_SECOND
    if isinstance(error, openai.APIStatusError):
        status = error.status_code
        _log_attempt(provider, model, str(status), latency_ms)
        if status == 429:
            _blocked_until[(provider, model)] = time.time() + _retry_after_seconds(error)
            return "429", False
        if status in RETIRED_STATUSES:
            _blocked_until[(provider, model)] = time.time() + RETIRED_COOLDOWN_SECONDS
            return f"{status}_retired", False
        if status in BAD_KEY_STATUSES:
            _blocked_until[(provider, model)] = time.time() + BAD_KEY_COOLDOWN_SECONDS
            return f"{status}_bad_key", False
        if status == TIMEOUT_STATUS or status >= SERVER_ERROR_MIN:
            return str(status), True
        return str(status), False  # other 4xx: skip for this call only
    if isinstance(error, openai.APIConnectionError):  # APITimeoutError is a subclass: reported as "timeout"
        _log_attempt(provider, model, type(error).__name__, latency_ms)
        return ("timeout" if isinstance(error, openai.APITimeoutError) else "connection_error"), True
    if isinstance(error, FirstTextTimeout):
        _log_attempt(provider, model, "first_text_timeout", latency_ms)
        return "timeout", True
    if isinstance(error, openai.APIError):  # an error event inside a stream
        _log_attempt(provider, model, type(error).__name__, latency_ms)
        return "stream_error", False
    if isinstance(error, ValueError):
        _log_attempt(provider, model, "no_choices", latency_ms)
        return "no_choices", False
    raise error


def _accept(provider: str, model: str, result: dict, validate, ttft_ms: float | None = None) -> str:
    """Run the built-in checks (empty, cut off) and validate() on a finished answer and log the attempt.
    Return "ok" or the failure reason."""
    invalid = _builtin_invalid_reason(result)
    if invalid:
        _log_attempt(provider, model, invalid, result["latency_ms"], result, ttft_ms)
        return invalid
    if validate is not None:
        try:
            validate(result["content"])
        except Exception as error:  # validate() rejects by raising anything
            _log_attempt(provider, model, "validate_failed", result["latency_ms"], result, ttft_ms)
            return f"validate_failed({type(error).__name__})"
    _log_attempt(provider, model, "ok", result["latency_ms"], result, ttft_ms)
    return "ok"


def _try_model(provider, model, system, messages, max_tokens, validate, timeout_seconds) -> tuple[dict | None, str]:
    """Return (result, "ok") on success or (None, failure reason)."""
    for attempt in range(1, MAX_TRIES_TRANSIENT + 1):
        started = time.perf_counter()
        try:
            result = call_model(provider, model, system, messages, max_tokens, timeout_seconds)
        except (openai.APIStatusError, openai.APIConnectionError, ValueError) as error:
            reason, retry = _handle_error(provider, model, error, started)
            if retry and attempt < MAX_TRIES_TRANSIENT:
                time.sleep(random.uniform(*RETRY_JITTER_SECONDS))
                continue
            return None, reason
        status = _accept(provider, model, result, validate)
        return (result, status) if status == "ok" else (None, status)
    raise AssertionError("unreachable")


def _usable_chain(messages: list[dict], chain: list[tuple[str, str]] | None) -> list[tuple[str, str]]:
    """Check the messages and the chain; return the chain models whose provider has a key."""
    _check_messages(messages)
    if chain is None:
        chain = get_chain()
    else:
        unknown = [provider for provider, _ in chain if provider not in PROVIDERS]
        if not chain or unknown:
            raise ValueError(f"chain must list (provider, model) pairs with known providers, got {chain!r}")
    usable = [(provider, model) for provider, model in chain if _api_key(provider)]
    if not usable:
        raise NoModelConfigured(NO_MODEL_CONFIGURED_MESSAGE)
    return usable


def _cooling_down(provider: str, model: str) -> bool:
    return _blocked_until.get((provider, model), 0) > time.time()


def complete(
    system: str,
    messages: list[dict],
    validate=None,
    max_tokens: int = MAX_TOKENS,
    chain: list[tuple[str, str]] | None = None,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
) -> dict:
    """Try the chain top to bottom; return the first valid answer plus "attempts" (earlier failures).

    chain: (provider, model) pairs to use instead of get_chain() (LLM_CHAIN or DEFAULT_CHAIN).
    timeout_seconds: per-request timeout for each attempt (the eval judges need longer than the app).
    """
    errors: list[str] = []
    for provider, model in _usable_chain(messages, chain):
        if _cooling_down(provider, model):
            errors.append(f"{provider}:{model}=cooldown")
            continue
        result, reason = _try_model(provider, model, system, messages, max_tokens, validate, timeout_seconds)
        if result is not None:
            return {**result, "attempts": errors}
        errors.append(f"{provider}:{model}={reason}")
    raise AllModelsFailed(ALL_MODELS_FAILED_PREFIX + ", ".join(errors))


# ---------- streaming ----------


def _partial_tag_length(text: str, tag: str) -> int:
    """Length of the longest end of text that is the start of tag (a tag split across stream chunks)."""
    for length in range(min(len(text), len(tag) - 1), 0, -1):
        if text.endswith(tag[:length]):
            return length
    return 0


class _ThinkFilter:
    """Removes <think>...</think> from streamed content, also when a tag is split across chunks. An unclosed
    <think> hides everything after it, as _strip_reasoning() does."""

    def __init__(self) -> None:
        self.inside = False
        self.pending = ""
        self.seen = False

    def feed(self, text: str) -> str:
        self.pending += text
        visible = []
        while True:
            tag = THINK_CLOSE if self.inside else THINK_OPEN
            index = self.pending.find(tag)
            if index >= 0:
                if not self.inside:
                    visible.append(self.pending[:index])
                    self.seen = True
                self.pending = self.pending[index + len(tag) :]
                self.inside = not self.inside
                continue
            cut = len(self.pending) - _partial_tag_length(self.pending, tag)
            if not self.inside:
                visible.append(self.pending[:cut])
            self.pending = self.pending[cut:]
            return "".join(visible)

    def flush(self) -> str:
        """The held-back text at the end of the stream ("" inside an unclosed <think>)."""
        text = "" if self.inside else self.pending
        self.pending = ""
        return text


def _close(stream) -> None:
    close = getattr(stream, "close", None)
    if close is not None:
        close()


def _stream_once(provider, model, system, messages, max_tokens, timeout_seconds, state: dict):
    """One streamed request: yields answer text only (never reasoning), returns the result dict of
    call_model() plus "ttft_ms". Sets state["text_sent"] once text has been yielded. Raises like call_model(),
    and FirstTextTimeout when no answer text arrives within timeout_seconds."""
    api_key = _require_key(provider)
    request = _build_request(model, system, messages, max_tokens, timeout_seconds)
    request["stream"] = True
    if STREAM_OPTIONS:
        request["stream_options"] = STREAM_OPTIONS
    if provider == "nvidia":
        _wait_for_nvidia_slot()
    started = time.perf_counter()
    stream = _client(provider, api_key).chat.completions.create(**request)
    think = _ThinkFilter()
    parts: list[str] = []
    ttft_ms = finish_reason = usage = None
    saw_choice = reasoning_field = False
    try:
        for chunk in stream:
            usage = getattr(chunk, "usage", None) or usage
            visible = ""
            if chunk.choices:
                saw_choice = True
                choice = chunk.choices[0]
                delta = choice.delta
                if delta is not None:
                    if getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None):
                        reasoning_field = True  # separate reasoning field: never yielded
                    visible = think.feed(delta.content or "")
                finish_reason = choice.finish_reason or finish_reason
            if not parts:
                visible = visible.lstrip()
            if visible:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * MS_PER_SECOND
                state["text_sent"] = True
                parts.append(visible)
                yield visible
            elif ttft_ms is None and time.perf_counter() - started > timeout_seconds:
                raise FirstTextTimeout(f"no answer text after {timeout_seconds} s")
        tail = think.flush()
        if not parts:
            tail = tail.lstrip()
        if tail:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - started) * MS_PER_SECOND
            state["text_sent"] = True
            parts.append(tail)
            yield tail
    finally:
        _close(stream)  # also when the caller stops reading early
    if not saw_choice:
        raise ValueError("no choices")
    return {
        "content": "".join(parts).strip(),
        "reasoning_present": reasoning_field or think.seen,
        "finish_reason": finish_reason,
        "provider": provider,
        "model": model,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "latency_ms": (time.perf_counter() - started) * MS_PER_SECOND,
        "ttft_ms": ttft_ms,
    }


def _stream_try_model(provider, model, system, messages, max_tokens, validate, timeout_seconds):
    """Like _try_model(), streaming: yields text and StreamReset, returns (result, "ok") or (None, reason).

    Before the first text token, failures are handled exactly as in _try_model() (one retry on timeouts, 5xx
    and connection errors; cooldowns) and nothing is shown. After it, this model is never retried: a broken
    stream or a failed check yields StreamReset(reason) and the caller moves on to the next model."""
    for attempt in range(1, MAX_TRIES_TRANSIENT + 1):
        started = time.perf_counter()
        state = {"text_sent": False}
        try:
            result = yield from _stream_once(provider, model, system, messages, max_tokens, timeout_seconds, state)
        except (openai.APIError, FirstTextTimeout, ValueError) as error:
            reason, retry = _handle_error(provider, model, error, started)
            if state["text_sent"]:
                yield StreamReset(reason)
                return None, reason
            if retry and attempt < MAX_TRIES_TRANSIENT:
                time.sleep(random.uniform(*RETRY_JITTER_SECONDS))
                continue
            return None, reason
        status = _accept(provider, model, result, validate, result["ttft_ms"])
        if status == "ok":
            return result, status
        if state["text_sent"]:
            yield StreamReset(status)
        return None, status
    raise AssertionError("unreachable")


def stream_complete(
    system: str,
    messages: list[dict],
    validate=None,
    max_tokens: int = MAX_TOKENS,
    chain: list[tuple[str, str]] | None = None,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
):
    """complete(), streamed. Yields, in order:
    - str: a piece of answer text (reasoning, in reasoning fields or <think> blocks, is never yielded);
    - StreamReset(reason): the text yielded so far failed (broken stream, empty, cut off, or validate()
      rejected it): discard it; the next model's text follows;
    - dict, last: the result of complete() plus "ttft_ms" (this model's time to first text).
    Raises AllModelsFailed / NoModelConfigured like complete() (after a StreamReset if text was shown).
    """
    errors: list[str] = []
    for provider, model in _usable_chain(messages, chain):
        if _cooling_down(provider, model):
            errors.append(f"{provider}:{model}=cooldown")
            continue
        result, reason = yield from _stream_try_model(
            provider, model, system, messages, max_tokens, validate, timeout_seconds
        )
        if result is not None:
            yield {**result, "attempts": errors}
            return
        errors.append(f"{provider}:{model}={reason}")
    raise AllModelsFailed(ALL_MODELS_FAILED_PREFIX + ", ".join(errors))


def ping() -> None:
    """Call each chain model once, separately (no failover)."""
    rows = []
    for provider, model in get_chain():
        if _api_key(provider) is None:
            rows.append((provider, model, "skipped(no key)", "", "", "", "", ""))
            continue
        try:
            result, source = _call_model_detailed(
                provider, model, PING_SYSTEM, [{"role": "user", "content": PING_USER}], MAX_TOKENS
            )
        except openai.APIStatusError as error:
            rows.append((provider, model, f"error {error.status_code}", "", "", "", "", ""))
            continue
        except (openai.APIConnectionError, ValueError) as error:
            rows.append((provider, model, f"error {type(error).__name__}", "", "", "", "", ""))
            continue
        status = _builtin_invalid_reason(result) or "ok"
        rows.append(
            (
                provider,
                model,
                f"{status} ({result['finish_reason']})",
                f"{result['latency_ms']:.0f}",
                f"{result['input_tokens']}/{result['output_tokens']}",
                str(result["reasoning_present"]),
                source or "none",
                repr(result["content"][:PING_PREVIEW_CHARS]),
            )
        )
    header = ("provider", "model", "status (finish)", "latency_ms", "in/out tok", "reasoning", "where", "content[:40]")
    widths = [max(len(str(row[i])) for row in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(str(value).ljust(width) for value, width in zip(row, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM client with failover")
    parser.add_argument("--ping", action="store_true", help="call each chain model once (no failover)")
    args = parser.parse_args()
    if not args.ping:
        parser.error("nothing to do; use --ping")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ping()


if __name__ == "__main__":
    main()
