"""Streamlit UI: a chat with follow-up questions and cited IRCC sources, streamed as the answer is written.
Chats live in the browser's sessionStorage."""

import itertools
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone

import streamlit as st

from quality import guardrails
import live_log
import retrieve
from generate import TraceIdFilter, answer_stream
from ingest import ServiceUnavailable
from llm import AllModelsFailed, NoModelConfigured, StreamReset

# Step logs in the terminal: model, timings, counts and guardrail names. Never the question or the answer.
# [abc123] is the question's trace id: every line one question causes carries it, also when sessions overlap.
# APP_LOG_LEVEL=DEBUG adds the detail lines (the top dense matches per search).
LOGGERS = ("generate", "retrieve", "guardrails", "cache", "ingest", "llm", "live_log")
LOG_LEVEL_ENV = "APP_LOG_LEVEL"
LOG_LEVELS = ("INFO", "DEBUG")
LOG_FORMAT = "%(asctime)s [%(trace_id)s] %(name)s: %(message)s"
log_level = os.environ.get(LOG_LEVEL_ENV, "INFO").strip().upper()
if log_level not in LOG_LEVELS:
    raise ValueError(f"{LOG_LEVEL_ENV} must be one of {', '.join(LOG_LEVELS)}, got {log_level!r}")
logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, datefmt="%H:%M:%S", force=True)
for handler in logging.getLogger().handlers:
    handler.addFilter(TraceIdFilter())  # on the handler: library records get "-" instead of failing the format
for logger_name in LOGGERS:
    logging.getLogger(logger_name).setLevel(log_level)

TITLE = "IRCC Immigration Assistant"
# Gemini's free tier may use the content sent for training, hence the personal-information warning.
DISCLAIMER = (
    "Answers come only from IRCC pages on canada.ca and may be out of date. Always check the linked source. "
    "This is not legal advice. Do not enter personal information (names, UCI or application numbers, "
    "passport details): questions are sent to third-party AI services. Questions and answers are stored for up to "
    f"{live_log.RETENTION_DAYS} days to check answer quality."
)
LOADING_MESSAGE = "Loading search models..."
WORKING_MESSAGE = "Searching IRCC pages and writing an answer..."
BUSY_MESSAGE = "The AI service is busy or unavailable. Please try again in a minute."
SEARCH_DOWN_MESSAGE = "The search database is not available, so no answer can be written. Please try again later."
NO_LLM_MESSAGE = "No AI service is set up for this app, so no answer can be written."
STARTUP_FAILED_MESSAGE = "The search database is not available, so the app cannot start. Reload the page to try again."
# Failures shown as a message plus the error's own text (it names the cause and the fix), never a stack trace.
# Any other error is a bug and is raised.
FAILURE_MESSAGES = (
    (ServiceUnavailable, SEARCH_DOWN_MESSAGE),  # Postgres stopped or refusing
    (NoModelConfigured, NO_LLM_MESSAGE),  # no API key at all
    (AllModelsFailed, BUSY_MESSAGE),  # every model failed or is cooling down
)
CHAT_INPUT_PLACEHOLDER = "Ask about Canadian immigration"
NEW_CHAT_LABEL = "New chat"
DELETE_CHAT_LABEL = "Delete this chat"
CHATS_HEADER = "Chats"
SEARCHED_FOR_PREFIX = "Searched for: "
INVALID_STORAGE_WARNING = "Saved chats in this tab could not be read, so they were cleared."
MS_PER_SECOND = 1000
STREAM_CURSOR = " ▌"  # after the text while it streams
RETRYING_MESSAGE = "_Checking the answer failed; trying again..._"  # after a StreamReset, until new text
FIRST_TEXT_LABEL = "first text"
TOTAL_LABEL = "total"
MARKDOWN_LINK_TEXT_CHARS = "[]"
REMOVED_PREFIX = "Removed before sending: "  # + kinds only, never the values

# Rate limits (the app only; eval never goes through the app).
MAX_QUESTIONS_PER_MINUTE = 5  # per browser session
MAX_QUESTIONS_PER_MINUTE_ALL = 20  # whole process, all sessions
RATE_WINDOW_SECONDS = 60
RATE_LIMIT_MESSAGE = "Too many questions at once. Please wait a minute."

# Chats are kept in the browser only (sessionStorage: survives a refresh, gone when the tab closes).
STORAGE_KEY = "ircc_chats"
MAX_CHATS = 20  # the oldest chat is dropped beyond this
MAX_MESSAGES_PER_CHAT = 50  # the oldest messages are dropped beyond this
TITLE_CHARS = 40
ROLES = ("user", "assistant")
ASSISTANT_KEYS = ("citations", "refused", "standalone_query", "caption")
CITATION_KEYS = ("n", "url", "title", "section", "last_modified")
SCORE_KEY = "rerank_score"  # optional in a citation: chats and cached answers from before Dec 23 have none
# Match label of a source, from its bge-reranker-base score (rerank.py RERANK_MODEL; re-derive if it changes).
# Cut-offs from 1,283 passages of 98 HelpCentre questions graded by the LLM judge against the official answer
# (quality/eval/results/judgments.jsonl x results_v3_*_bge*.json scored_candidates, Dec 23): share graded 1 or 2 was
# 84% at >= 5 (n=196), 55% from 0 to 5 (n=724), 35% below 0 (n=363).
MATCH_LABELS = ((5.0, "strong match"), (0.0, "moderate match"))  # (lowest score, label), best first
WEAK_MATCH_LABEL = "weak match"
MATCH_NOTE = (
    "Match: how closely each source fits the question, from the search ranking. It is not a check of the answer."
)
CHAT_KEYS = ("id", "title", "created_at", "messages")

# st.session_state keys
STATE_STORE = "chat_store"  # {"active_id": str | None, "chats": [...]}, loaded once per browser session
STATE_INVALID = "chat_store_invalid"  # True once, when the stored JSON could not be used
STATE_QUESTION_TIMES = "question_times"  # time.monotonic() of this session's recent questions
BRIDGE_KEY = "chat_storage_bridge"

# Built-in st.components.v2 bridge (no extra package). The JS runs on the app page whenever `data` changes.
# mode "load": read sessionStorage and send it to Python as {"raw": string or null} (a rerun follows).
# mode "save": write the JSON string that Python passed in.
BRIDGE_JS = """
export default function (component) {
    const { data, setStateValue } = component;
    if (!data) return;
    if (data.mode === "load") {
        setStateValue("stored", { raw: window.sessionStorage.getItem(data.storage_key) });
    } else if (data.mode === "save") {
        window.sessionStorage.setItem(data.storage_key, data.value);
    }
}
"""
chat_storage_bridge = st.components.v2.component("ircc_chat_storage", js=BRIDGE_JS)


@st.cache_resource
def load_models() -> bool:
    retrieve.warm_up()
    return True


@st.cache_resource
def process_question_times() -> tuple[threading.Lock, deque]:
    """Question times of the whole process. Streamlit re-runs this script on every interaction, so a plain
    module variable would reset; cache_resource keeps one lock and one deque per process."""
    return threading.Lock(), deque()


def allow_question() -> bool:
    """Under both rate limits? If so, count this question in both."""
    now = time.monotonic()
    session_times = [t for t in st.session_state.get(STATE_QUESTION_TIMES, []) if now - t < RATE_WINDOW_SECONDS]
    st.session_state[STATE_QUESTION_TIMES] = session_times
    if len(session_times) >= MAX_QUESTIONS_PER_MINUTE:
        return False
    lock, all_times = process_question_times()
    with lock:
        while all_times and now - all_times[0] >= RATE_WINDOW_SECONDS:
            all_times.popleft()
        if len(all_times) >= MAX_QUESTIONS_PER_MINUTE_ALL:
            return False
        all_times.append(now)
    session_times.append(now)
    return True


# ---------- storage ----------


def empty_store() -> dict:
    return {"active_id": None, "chats": []}


def valid_message(message) -> bool:
    if not isinstance(message, dict) or message.get("role") not in ROLES or not isinstance(message.get("content"), str):
        return False
    if message["role"] == "user":
        return True
    citations = message.get("citations")
    return (
        all(key in message for key in ASSISTANT_KEYS)
        and isinstance(citations, list)
        and all(isinstance(c, dict) and all(key in c for key in CITATION_KEYS) for c in citations)
        and all(valid_score(c.get(SCORE_KEY)) for c in citations)
    )


def valid_score(score) -> bool:
    return score is None or (isinstance(score, (int, float)) and not isinstance(score, bool))


def valid_chat(chat) -> bool:
    return (
        isinstance(chat, dict)
        and all(key in chat for key in CHAT_KEYS)
        and isinstance(chat["messages"], list)
        and all(valid_message(message) for message in chat["messages"])
    )


def parse_store(raw: str | None) -> tuple[dict, bool]:
    """(store, invalid). Nothing stored -> empty store. Anything unusable -> empty store and invalid=True."""
    if not raw:
        return empty_store(), False
    try:
        store = json.loads(raw)
    except ValueError:
        return empty_store(), True
    if not isinstance(store, dict) or not isinstance(store.get("chats"), list):
        return empty_store(), True
    if not all(valid_chat(chat) for chat in store["chats"]):
        return empty_store(), True
    ids = {chat["id"] for chat in store["chats"]}
    if store.get("active_id") is not None and store["active_id"] not in ids:
        return empty_store(), True
    return {"active_id": store.get("active_id"), "chats": store["chats"]}, False


def load_store(bridge_slot) -> bool:
    """Load the chats from sessionStorage once per browser session. False while the browser has not answered yet."""
    if STATE_STORE in st.session_state:
        return True
    with bridge_slot:
        result = chat_storage_bridge(
            key=BRIDGE_KEY,
            data={"mode": "load", "storage_key": STORAGE_KEY},
            on_stored_change=lambda: None,
        )
    stored = result.stored  # None on the first run: the browser answers and triggers a rerun
    if stored is None:
        return False
    store, invalid = parse_store(stored.get("raw"))
    st.session_state[STATE_STORE] = store
    st.session_state[STATE_INVALID] = invalid
    return True


def save_store(bridge_slot) -> None:
    """Write the chats back to sessionStorage. Only ever called after a successful load_store()."""
    with bridge_slot:
        chat_storage_bridge(
            key=BRIDGE_KEY,
            data={"mode": "save", "storage_key": STORAGE_KEY, "value": json.dumps(store(), ensure_ascii=False)},
            on_stored_change=lambda: None,
        )


def store() -> dict:
    return st.session_state[STATE_STORE]


def active_chat() -> dict | None:
    return next((chat for chat in store()["chats"] if chat["id"] == store()["active_id"]), None)


def start_chat(first_question: str) -> dict:
    chat = {
        "id": uuid.uuid4().hex,
        "title": first_question[:TITLE_CHARS],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "messages": [],
    }
    chats = store()["chats"]
    chats.append(chat)
    chats.sort(key=lambda c: c["created_at"])
    del chats[: max(0, len(chats) - MAX_CHATS)]  # drop the oldest
    store()["active_id"] = chat["id"]
    return chat


def add_message(chat: dict, message: dict) -> None:
    chat["messages"].append(message)
    del chat["messages"][: max(0, len(chat["messages"]) - MAX_MESSAGES_PER_CHAT)]


def open_chat(chat_id: str) -> None:
    store()["active_id"] = chat_id


def new_chat() -> None:
    store()["active_id"] = None  # the chat is created with its first question


def delete_active_chat() -> None:
    active_id = store()["active_id"]
    store()["chats"] = [chat for chat in store()["chats"] if chat["id"] != active_id]
    store()["active_id"] = None


# ---------- rendering ----------


def escape_dollars(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; fees like $150 must stay plain text."""
    return text.replace("$", "\\$")


def link_text(text: str) -> str:
    for char in MARKDOWN_LINK_TEXT_CHARS:
        text = text.replace(char, "\\" + char)
    return escape_dollars(text)


def match_label(score: float | None) -> str | None:
    """The match label for a reranker score; None when there is no score (no reranker, older chats)."""
    if score is None:
        return None
    return next((label for lowest, label in MATCH_LABELS if score >= lowest), WEAK_MATCH_LABEL)


def source_line(citation: dict) -> str:
    label = citation["title"]
    if citation["section"]:
        label = f"{label} — {citation['section']}"
    line = f"\\[{citation['n']}\\] [{link_text(label)}]({citation['url']}) (updated {citation['last_modified']})"
    match = match_label(citation.get(SCORE_KEY))
    return f"{line} · {match}" if match else line


def status_caption(result: dict) -> str:
    timings = result["timings_ms"]
    parts = []
    if timings["first_text"] is not None:  # None when nothing streamed (blocked question, cache hit)
        parts.append(f"{FIRST_TEXT_LABEL} {timings['first_text'] / MS_PER_SECOND:.1f} s")
    parts.append(f"{TOTAL_LABEL} {timings['total'] / MS_PER_SECOND:.1f} s")
    if result["model"]:  # None when a guardrail answered without the LLM
        parts.append(result["model"])
    cache = result["cache"]
    if cache and cache["kind"] == "answer":
        parts.append(f"cached (similarity {cache['similarity']:.2f})")
    elif cache:
        parts.append(f"reused cached search (similarity {cache['similarity']:.2f})")
    return " · ".join(parts)


def assistant_message(result: dict) -> dict:
    """What is stored for an answer. Never chunks or chunk text."""
    guardrail = result["guardrail"]
    fixed_message = guardrail is not None and guardrail["action"] != guardrails.REDACTED
    return {
        "role": "assistant",
        "content": result["answer"],
        "citations": [
            {**{key: c[key] for key in CITATION_KEYS}, SCORE_KEY: c.get(SCORE_KEY)} for c in result["citations"]
        ],
        "refused": result["refused"] or fixed_message,  # shown as a notice, like a refusal
        "standalone_query": result["standalone_query"],
        "caption": status_caption(result),
    }


def show_assistant(message: dict, question: str | None) -> None:
    if question is not None and message["standalone_query"].strip() != question.strip():
        st.caption(escape_dollars(SEARCHED_FOR_PREFIX + message["standalone_query"]))
    if message["refused"]:
        st.info(escape_dollars(message["content"]))
    else:
        st.markdown(escape_dollars(message["content"]))
        if message["citations"]:
            st.subheader("Sources")
            st.markdown("\n".join(f"- {source_line(c)}" for c in message["citations"]))
            if any(c.get(SCORE_KEY) is not None for c in message["citations"]):
                st.caption(MATCH_NOTE)
    st.caption(message["caption"])


def show_stream(events, placeholder) -> dict:
    """Show the streamed text in placeholder and return the final result dict. A StreamReset clears the text
    (it failed a check; the next model's text may follow). The caller shows result["answer"] in its place."""
    shown = ""
    for event in events:
        if isinstance(event, str):
            shown += event
            placeholder.markdown(escape_dollars(shown) + STREAM_CURSOR)
        elif isinstance(event, StreamReset):
            shown = ""
            placeholder.markdown(RETRYING_MESSAGE)
        elif isinstance(event, dict):
            return event
        else:
            raise TypeError(f"unexpected stream event: {type(event).__name__}")
    raise ValueError("answer stream ended without a result")  # a bug, not an outage


def show_failure(error: Exception) -> None:
    """The message for a FAILURE_MESSAGES error, and the error's own text as a caption."""
    st.error(next(message for error_type, message in FAILURE_MESSAGES if isinstance(error, error_type)))
    st.caption(escape_dollars(str(error)))


def show_user(message: dict) -> None:
    st.markdown(escape_dollars(message["content"]))
    if message.get("removed"):
        st.caption(escape_dollars(message["removed"]))


def show_messages(messages: list[dict]) -> None:
    question = None
    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                question = message["content"]
                show_user(message)
            else:
                show_assistant(message, question)


def show_sidebar() -> None:
    sidebar = st.sidebar
    sidebar.button(NEW_CHAT_LABEL, on_click=new_chat, width="stretch")
    chats = sorted(store()["chats"], key=lambda c: c["created_at"], reverse=True)
    if chats:
        sidebar.subheader(CHATS_HEADER)
    for chat in chats:
        is_active = chat["id"] == store()["active_id"]
        sidebar.button(
            escape_dollars(chat["title"]),
            key=f"open_chat_{chat['id']}",
            on_click=open_chat,
            args=(chat["id"],),
            type="primary" if is_active else "secondary",
            width="stretch",
        )
    if active_chat() is not None:
        sidebar.button(DELETE_CHAT_LABEL, on_click=delete_active_chat, width="stretch")


def ask(question: str) -> None:
    """Check the rate limits, redact personal details, show and store the (redacted) question, answer it with
    this chat's earlier turns as history, show and store the answer."""
    if not allow_question():
        st.warning(RATE_LIMIT_MESSAGE)
        return
    question, kinds = guardrails.redact(question)  # answer() redacts too; this keeps it out of the chat store
    chat = active_chat() or start_chat(question)
    history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"]]
    user_message = {"role": "user", "content": question}
    if kinds:
        user_message["removed"] = REMOVED_PREFIX + ", ".join(guardrails.KIND_LABELS[kind] for kind in kinds)
    add_message(chat, user_message)
    with st.chat_message("user"):
        show_user(user_message)
    with st.chat_message("assistant"):
        placeholder = st.empty()  # the streamed text, then the checked answer in its place
        events = answer_stream(question, history=history)
        try:
            with st.spinner(WORKING_MESSAGE):  # guardrails, rewrite, cache, retrieval, until the first event
                first = next(events, None)
            if first is None:
                raise ValueError("answer stream ended without a result")  # a bug, not an outage
            result = show_stream(itertools.chain([first], events), placeholder)
        except tuple(error_type for error_type, _ in FAILURE_MESSAGES) as error:
            placeholder.empty()  # no half-streamed text left above the message
            show_failure(error)  # shown, not stored as an answer
            return
        except Exception:
            placeholder.empty()  # no half-streamed text left above the error
            raise
        message = assistant_message(result)
        with placeholder.container():  # sources only now, from the checked result
            show_assistant(message, question)
    add_message(chat, message)
    live_log.record(result)  # after the answer is on screen; never raises for a database problem


def main() -> None:
    st.title(TITLE)
    st.caption(DISCLAIMER)
    bridge_slot = st.sidebar.empty()  # fixed position, filled at the end of the run
    if not load_store(bridge_slot):
        st.stop()  # nothing rendered yet: no empty chat flashes before the stored chats arrive
    if st.session_state.pop(STATE_INVALID, False):
        st.warning(INVALID_STORAGE_WARNING)
    try:
        with st.spinner(LOADING_MESSAGE):
            load_models()  # not cached when it raises: the next run (page reload) tries again
    except ServiceUnavailable as error:
        st.error(STARTUP_FAILED_MESSAGE)
        st.caption(escape_dollars(str(error)))
        st.stop()

    question = st.chat_input(CHAT_INPUT_PLACEHOLDER)
    chat = active_chat()
    if chat is not None:
        show_messages(chat["messages"])
    if question and question.strip():
        ask(question.strip())
    show_sidebar()  # after ask(): a new chat appears in the list in the same run
    save_store(bridge_slot)


main()
