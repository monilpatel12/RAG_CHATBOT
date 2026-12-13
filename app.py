"""Streamlit UI: one question, one answer, cited IRCC sources."""

import streamlit as st

import retrieve
from generate import answer

TITLE = "IRCC Immigration Assistant"
# Gemini's free tier may use the content sent for training, hence the personal-information warning.
DISCLAIMER = (
    "Answers come only from IRCC pages on canada.ca and may be out of date. Always check the linked source. "
    "This is not legal advice. Do not enter personal information (names, UCI or application numbers, "
    "passport details): questions are sent to third-party AI services."
)
LOADING_MESSAGE = "Loading search models..."
WORKING_MESSAGE = "Searching IRCC pages and writing an answer..."
BUSY_MESSAGE = "The AI service is busy or unavailable. Please try again in a minute."
QUESTION_LABEL = "Your question"
SUBMIT_LABEL = "Ask"
MS_PER_SECOND = 1000
MARKDOWN_LINK_TEXT_CHARS = "[]"


@st.cache_resource
def load_models() -> bool:
    retrieve.warm_up()
    return True


def escape_dollars(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; fees like $150 must stay plain text."""
    return text.replace("$", "\\$")


def link_text(text: str) -> str:
    for char in MARKDOWN_LINK_TEXT_CHARS:
        text = text.replace(char, "\\" + char)
    return escape_dollars(text)


def source_line(citation: dict) -> str:
    label = citation["title"]
    if citation["section"]:
        label = f"{label} — {citation['section']}"
    return f"\\[{citation['n']}\\] [{link_text(label)}]({citation['url']})"


def status_caption(result: dict) -> str:
    parts = [f"{result['timings_ms']['total'] / MS_PER_SECOND:.1f} s", result["model"]]
    cache = result["cache"]
    if cache and cache["kind"] == "answer":
        parts.append(f"cached (similarity {cache['similarity']:.2f})")
    elif cache:
        parts.append(f"reused cached search (similarity {cache['similarity']:.2f})")
    return " · ".join(parts)


def show_result(result: dict) -> None:
    if result["refused"]:
        st.info(escape_dollars(result["answer"]))
    else:
        st.markdown(escape_dollars(result["answer"]))
        if result["citations"]:
            st.subheader("Sources")
            st.markdown("\n".join(f"- {source_line(c)}" for c in result["citations"]))
    st.caption(status_caption(result))


def main() -> None:
    st.title(TITLE)
    st.caption(DISCLAIMER)
    with st.spinner(LOADING_MESSAGE):
        load_models()

    with st.form("question_form"):
        question = st.text_input(QUESTION_LABEL)
        submitted = st.form_submit_button(SUBMIT_LABEL)
    if not submitted or not question.strip():
        return

    with st.spinner(WORKING_MESSAGE):
        try:
            result = answer(question.strip())
        except RuntimeError as error:
            st.error(BUSY_MESSAGE)
            st.caption(str(error))
            return
    show_result(result)


main()
