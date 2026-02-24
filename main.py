from dotenv import load_dotenv

load_dotenv()

import io
import json
import streamlit as st
from ollama import chat, web_search
from pypdf import PdfReader
from docx import Document as DocxDocument
import pandas as pd

MODEL = "qwen3:8b"
MAX_TOOL_RESULT_CHARS = 8000
SYSTEM_CONTEXT_INSTRUCTIONS = (
    "You have the following document context. Answer from it when possible. "
    "If the answer is not fully in the documents or the user asks for 'latest info', "
    "use the web_search tool to get up-to-date information."
)


def extract_text_from_pdf(stream) -> str:
    reader = PdfReader(stream)
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def extract_text_from_docx(stream) -> str:
    doc = DocxDocument(stream)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def extract_text_from_xlsx(stream) -> str:
    df = pd.read_excel(stream, sheet_name=None, header=None)
    parts = []
    for sheet_name, frame in df.items():
        parts.append(f"--- Sheet: {sheet_name} ---")
        parts.append(frame.to_string(index=False, header=False))
    return "\n\n".join(parts)


def _truncate_result(s: str) -> str:
    if len(s) <= MAX_TOOL_RESULT_CHARS:
        return s
    return s[:MAX_TOOL_RESULT_CHARS] + "\n\n… [truncated]"


def _get_msg_attr(m, attr: str, default=None):
    if hasattr(m, attr):
        return getattr(m, attr, default)
    if isinstance(m, dict):
        return m.get(attr, default)
    return default


def stream_assistant_reply(messages: list, system_context: str | None = None) -> str:
    """Generator: stream thinking + content; run web_search when requested; yield text for UI."""
    messages = list(messages)
    if system_context:
        system_msg = f"{SYSTEM_CONTEXT_INSTRUCTIONS}\n\n--- Document context ---\n\n{system_context}"
        messages = [{"role": "system", "content": system_msg}] + messages
    full_text_parts = []

    while True:
        thinking = ""
        content = ""
        tool_calls_list = []

        try:
            stream = chat(
                model=MODEL,
                messages=messages,
                tools=[web_search],
                stream=True,
                think=True,
                options={"num_ctx": 32768},
            )
        except Exception as e:
            st.error(f"Chat error: {e}")
            if "OLLAMA_API_KEY" in str(e) or "Bearer" in str(e) or "Authorization" in str(e):
                st.info("Set OLLAMA_API_KEY in your .env file (and do not commit .env).")
            yield ""
            return ""

        for chunk in stream:
            try:
                m = chunk.message if hasattr(chunk, "message") else chunk.get("message", {})
                t = _get_msg_attr(m, "thinking")
                if t:
                    thinking += t
                    yield t
                c = _get_msg_attr(m, "content")
                if c:
                    content += c
                    yield c
                tcs = _get_msg_attr(m, "tool_calls")
                if tcs:
                    tool_calls_list = list(tcs)
            except Exception:
                pass

        full_text_parts.append(thinking)
        full_text_parts.append(content)

        if not tool_calls_list:
            break

        def tc_name(tc):
            f = getattr(tc, "function", None) or (tc.get("function") if isinstance(tc, dict) else None)
            return getattr(f, "name", None) if f and not isinstance(f, dict) else (f.get("name") if isinstance(f, dict) else None)

        def tc_args(tc):
            f = getattr(tc, "function", None) or (tc.get("function") if isinstance(tc, dict) else None)
            if f is None:
                return {}
            a = getattr(f, "arguments", None) if not isinstance(f, dict) else f.get("arguments")
            if isinstance(a, dict):
                return a
            if isinstance(a, str):
                try:
                    return json.loads(a) or {}
                except Exception:
                    return {}
            return {}

        assistant_msg = {"role": "assistant", "content": content or "", "thinking": thinking or None}
        if tool_calls_list:
            assistant_msg["tool_calls"] = [
                {"function": {"name": tc_name(tc), "arguments": tc_args(tc)}} for tc in tool_calls_list
            ]
        messages.append(assistant_msg)

        yield "\n\n*Searching the web…*\n\n"

        for tc in tool_calls_list:
            name = tc_name(tc)
            args = tc_args(tc)
            if name != "web_search":
                messages.append({"role": "tool", "tool_name": name, "content": "Unknown tool."})
                continue
            try:
                result = web_search(**args)
                result_str = str(result)
                messages.append({"role": "tool", "tool_name": name, "content": _truncate_result(result_str)})
            except ValueError as e:
                if "OLLAMA_API_KEY" in str(e) or "Bearer" in str(e):
                    st.error("OLLAMA_API_KEY is not set. Add it to your .env file (do not commit .env).")
                else:
                    st.error(f"Web search error: {e}")
                messages.append({"role": "tool", "tool_name": name, "content": str(e)})
            except Exception as e:
                st.error(f"Web search error: {e}")
                messages.append({"role": "tool", "tool_name": name, "content": str(e)})

    full_text = "".join(full_text_parts)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    st.session_state.messages.append({"role": "assistant", "content": full_text.strip() or "(No response)"})
    return full_text


def main():
    st.set_page_config(page_title="Chat with Files & Web", layout="wide")
    st.title("Chat with Files & Web (qwen3:8b)")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "document_context" not in st.session_state:
        st.session_state.document_context = ""

    with st.sidebar:
        st.header("Upload files")
        uploaded = st.file_uploader(
            "PDF, Word, or Excel",
            type=["pdf", "docx", "xlsx"],
            accept_multiple_files=True,
        )
        uploaded_names = tuple(f.name for f in uploaded) if uploaded else ()
        if "uploaded_names" not in st.session_state:
            st.session_state.uploaded_names = ()
        if uploaded and uploaded_names != st.session_state.uploaded_names:
            st.session_state.uploaded_names = uploaded_names
            parts = []
            for f in uploaded:
                try:
                    raw = f.read()
                    f.seek(0)
                    if f.name.lower().endswith(".pdf"):
                        parts.append(extract_text_from_pdf(io.BytesIO(raw)))
                    elif f.name.lower().endswith(".docx"):
                        parts.append(extract_text_from_docx(io.BytesIO(raw)))
                    elif f.name.lower().endswith(".xlsx"):
                        parts.append(extract_text_from_xlsx(io.BytesIO(raw)))
                except Exception as e:
                    st.warning(f"Could not read {f.name}: {e}")
            if parts:
                st.session_state.document_context = "\n\n---\n\n".join(parts)
                st.success(f"Loaded {len(uploaded)} file(s).")
        if not uploaded:
            st.session_state.uploaded_names = ()
            st.session_state.document_context = ""
        if st.session_state.document_context:
            st.caption("Document context is active. Ask questions or request 'latest info' for web search.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg.get("content", ""))

    if prompt := st.chat_input("Your message"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            try:
                st.write_stream(
                    stream_assistant_reply(
                        st.session_state.messages,
                        system_context=st.session_state.document_context or None,
                    )
                )
            except Exception as e:
                st.error(f"Error: {e}")


if __name__ == "__main__":
    main()
