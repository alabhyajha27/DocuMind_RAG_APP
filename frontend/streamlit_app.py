"""DocuMind web interface. Talks only to the FastAPI backend."""

import os
import re
import uuid
from pathlib import Path

import httpx
import streamlit as st
from dotenv import dotenv_values

# Read only the two values the UI needs; the Groq key stays with the backend.
DOTENV = dotenv_values(Path(__file__).resolve().parent.parent / ".env")


def env(name: str, default: str = "") -> str:
    return os.getenv(name) or DOTENV.get(name) or default


API_URL = env("DOCUMIND_API_URL", "http://localhost:8000").rstrip("/")
API_KEY = env("APP_API_KEY")

CSS = """
<style>
.block-container { max-width: 880px; padding-top: 3.5rem; }
h1, h2, h3 { font-family: Charter, 'Source Serif 4', Georgia, serif; letter-spacing: -0.01em; }
.brand { font: 700 1.6rem Charter, Georgia, serif; }
.brand mark, .hero mark { background: linear-gradient(transparent 55%, #ffe066 55%); color: inherit; }
.hero { font: 600 2.2rem/1.25 Charter, Georgia, serif; margin: 1rem 0 .5rem; }
[data-testid="stChatMessage"] { border-bottom: 1px solid #dde1ea; line-height: 1.65; }
[data-testid="stExpander"] { border-left: 4px solid #ffe066; }
</style>
"""


def api(method: str, path: str, **kwargs) -> httpx.Response | None:
    """Call the backend; show a readable message on failure."""
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        response = httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=180, **kwargs)
    except httpx.HTTPError:
        st.error(f"Cannot reach the API at {API_URL}. Start the backend, then reload.")
        return None
    if response.is_error:
        try:
            body = response.json()
            detail = body.get("detail") or "; ".join(
                f"{e['filename']}: {e['detail']}" for e in body.get("errors", [])
            )
        except ValueError:
            detail = response.text[:200]
        st.error(f"{detail} (HTTP {response.status_code})")
        return None
    return response


def escape(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>#$])", r"\\\1", text)


def upload_section() -> None:
    st.subheader("Add documents")
    files = st.file_uploader(
        "PDF files", type="pdf", accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader}", label_visibility="collapsed",
    )
    if st.button("Index documents", type="primary", disabled=not files, use_container_width=True):
        payload = [("files", (f.name, f.getvalue(), "application/pdf")) for f in files]
        with st.spinner("Reading and indexing. The first run also loads the model."):
            response = api("POST", "/documents/upload", files=payload)
        if response:
            body = response.json()
            st.session_state.notices = [
                ("success", f"Indexed {d['filename']}: {d['page_count']} pages, {d['chunk_count']} passages"
                 + (f" ({len(d['empty_pages'])} pages had no text)" if d["empty_pages"] else ""))
                for d in body["documents"]
            ] + [("error", f"{e['filename']}: {e['detail']}") for e in body["errors"]]
            st.session_state.uploader += 1  # reset the file picker
            st.rerun()
    for kind, message in st.session_state.pop("notices", []):
        getattr(st, kind)(message)


def library_section() -> None:
    response = api("GET", "/documents")
    documents = response.json() if response else []
    st.subheader(f"Library ({len(documents)})")
    if not documents:
        st.caption("No documents indexed yet.")
    for doc in documents:
        name, button = st.columns([5, 2], vertical_alignment="center")
        name.markdown(f"{escape(doc['filename'])}  \n:gray[{doc['page_count']} pages]")
        if button.button("Delete", key=f"del_{doc['document_id']}"):
            if api("DELETE", f"/documents/{doc['document_id']}") is not None:
                st.rerun()


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    cited = [s for s in sources if s["cited"]]
    if cited:
        st.caption("Sources: " + "; ".join(
            f"{s['label']} {escape(s['filename'])}, page {s['page_number']}" for s in cited
        ))
    with st.expander(f"Retrieved passages ({len(sources)})"):
        for s in sources:
            flag = " (cited)" if s["cited"] else ""
            st.markdown(f"**{s['label']}** {escape(s['filename'])}, page {s['page_number']}. "
                        f"Similarity {s['score']:.3f}{flag}")
            st.markdown(f"> {escape(s['text'])}")


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        content = message["content"]
        st.markdown(content if message["role"] == "assistant" else escape(content))
        if message.get("query") and message["query"] != message.get("question"):
            st.caption(f"Searched for: {escape(message['query'])}")
        show_sources(message.get("sources", []))


def main() -> None:
    st.set_page_config(page_title="DocuMind", page_icon="📑", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    state = st.session_state
    state.setdefault("session_id", str(uuid.uuid4()))
    state.setdefault("messages", [])
    state.setdefault("uploader", 0)

    with st.sidebar:
        st.markdown('<div class="brand"><mark>DocuMind</mark></div>', unsafe_allow_html=True)
        st.caption("Intelligent PDF research assistant")
        upload_section()
        library_section()
        with st.expander("Retrieval settings"):
            health = api("GET", "/health")
            defaults = health.json() if health else {}
            options = ["numpy", "faiss"]
            backend = st.selectbox(
                "Search backend", options, index=options.index(defaults.get("backend", "numpy"))
            )
            top_k = st.slider("Passages to retrieve", 1, 20, defaults.get("top_k", 5))
            threshold = st.slider(
                "Minimum similarity", -1.0, 1.0, defaults.get("similarity_threshold", 0.25), 0.05
            )
        if st.button("Clear chat", use_container_width=True):
            if api("DELETE", f"/chat/{state.session_id}") is not None:
                state.messages = []
                state.session_id = str(uuid.uuid4())
                st.rerun()

    if not state.messages:
        st.markdown('<div class="hero">Ask your documents.<br><mark>Check every answer.</mark></div>',
                    unsafe_allow_html=True)
        st.write("Add PDFs in the sidebar, then ask a question. Each answer lists the "
                 "document, page and passage it came from.")
    for message in state.messages:
        show_message(message)

    if question := st.chat_input("Ask a question about your documents", max_chars=2000):
        state.messages.append({"role": "user", "content": question})
        show_message(state.messages[-1])
        with st.spinner("Searching and writing an answer"):
            response = api("POST", "/chat", json={
                "question": question, "session_id": state.session_id, "top_k": top_k,
                "similarity_threshold": threshold, "backend": backend,
            })
        if response:
            body = response.json()
            state.messages.append({
                "role": "assistant", "content": body["answer"], "sources": body["sources"],
                "query": body["search_query"], "question": question.strip(),
            })
            st.rerun()


main()
