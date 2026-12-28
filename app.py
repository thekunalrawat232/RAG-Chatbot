"""
app.py
------
Streamlit front-end for the RAG PDF Chatbot.

Flow:
  1. The user uploads one or more PDFs from the welcome screen (more can be
     added, or removed, from the sidebar later).
  2. Each PDF is parsed, chunked, embedded and added to a FAISS index kept in
     session state, so it is NOT re-built on every page interaction.
  3. For each question the app retrieves the top-k relevant chunks, builds a
     prompt that instructs Gemini to cite page numbers, and streams the answer.
  4. Chat history, including the passages behind each answer, lives in session
     state and is rendered on every run.

Markup and styling live in ui.py and assets/styles.css.
"""

import os
import tempfile
from collections.abc import Iterator

import streamlit as st
from dotenv import load_dotenv
from google import genai

import ui
from rag_pipeline import parse_pdf, chunk_documents, build_vector_store, retrieve_chunks

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

STARTER_QUESTIONS = [
    "Summarize the main points",
    "What are the key dates and numbers?",
    "What conclusions or recommendations are made?",
]

st.set_page_config(page_title="PDF Chat", page_icon=":material/menu_book:", layout="wide")
ui.load_styles()

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------

state = st.session_state
state.setdefault("vector_store", None)
state.setdefault("documents", {})        # file name -> {"pages", "chunk_ids"}
state.setdefault("chat_history", [])     # {"role", "content", "sources"?}
state.setdefault("notices", [])          # upload problems to show once
state.setdefault("pending_question", None)
state.setdefault("uploader_key", 0)      # bumped to empty the upload widget

# ---------------------------------------------------------------------------
# DOCUMENTS
# ---------------------------------------------------------------------------

def index_file(uploaded_file) -> None:
    """Parse, chunk and embed one PDF, then add it to the index."""
    name = uploaded_file.name
    if name in state.documents:
        state.notices.append(f"{name} is already added. Remove it first to replace it.")
        return

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        pages = parse_pdf(tmp_path)
        if not pages:
            state.notices.append(
                f"{name} has no readable text. If it is a scan, run it through OCR first."
            )
            return

        chunks = chunk_documents(pages)
        for chunk in chunks:
            chunk.metadata["source"] = name

        if state.vector_store is None:
            state.vector_store = build_vector_store(chunks)
            chunk_ids = list(state.vector_store.index_to_docstore_id.values())
        else:
            chunk_ids = state.vector_store.add_documents(chunks)
        state.documents[name] = {"pages": len(pages), "chunk_ids": chunk_ids}
    except Exception as e:
        state.notices.append(f"{name} could not be read: {e}")
    finally:
        if tmp_path is not None:
            os.unlink(tmp_path)


def upload_area() -> None:
    """Render the PDF uploader and index whatever is dropped into it."""
    files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"upload_{state.uploader_key}",
    )
    if files:
        for file in files:
            with st.spinner(f"Reading {file.name}"):
                index_file(file)
        state.uploader_key += 1
        st.rerun()


def show_notices() -> None:
    """Show upload problems once, in the main area so phones see them too."""
    for notice in state.notices:
        st.warning(notice, icon=":material/error:")
    state.notices = []


def remove_document(name: str) -> None:
    """Drop one document from the index; removing the last one starts over."""
    document = state.documents.pop(name)
    if state.documents:
        state.vector_store.delete(document["chunk_ids"])
    else:
        state.vector_store = None
        state.chat_history = []


def clear_chat() -> None:
    state.chat_history = []


def ask_starter(question: str) -> None:
    state.pending_question = question

# ---------------------------------------------------------------------------
# ANSWERING
# ---------------------------------------------------------------------------

def build_prompt(question: str, context_chunks: list) -> str:
    """
    Construct the prompt that will be sent to Gemini.

    Parameters
    ----------
    question : str
        The user's question.
    context_chunks : list[Document]
        Relevant chunks retrieved from the FAISS index.

    Returns
    -------
    str
        The fully-assembled prompt string.
    """
    context_parts = []
    for doc in context_chunks:
        page = doc.metadata.get("page_num", "unknown")
        source = doc.metadata.get("source", "unknown")
        context_parts.append(f"[{source} | Page {page}]\n{doc.page_content}")

    context_text = "\n\n---\n\n".join(context_parts)

    return f"""You are a helpful assistant that answers questions strictly based on the provided document excerpts.

INSTRUCTIONS:
- Answer the question using ONLY the information in the context below.
- First decide what kind of message this is:
  1. Greeting, thanks, or a question about you: reply in one or two friendly sentences. Say you are PDF Chat, an assistant that answers questions about the uploaded PDFs. Do not cite pages.
  2. General question unrelated to the documents (maths, trivia, coding): say you only answer from the uploaded PDFs, and invite a question about them. Do not cite pages.
  3. Question about the documents: answer it and cite the page number(s). If the answer is missing, say "I could not find this information in the uploaded documents."
- If unsure, treat it as type 3.
- If the context spans more than one document, name the document as well.
- Be concise but thorough.
- If the question asks for an amount, find every number needed in the context, show the calculation, and give the final figure.
- Cite only the pages that contain the facts you used.

CONTEXT FROM DOCUMENTS:
{context_text}

QUESTION:
{question}

ANSWER:"""


def stream_answer(prompt: str) -> Iterator[str]:
    """
    Stream the Gemini 3.5 Flash-Lite answer to a prompt, piece by piece.

    Problems (missing key, API failure) are yielded as readable text so they
    appear in the conversation instead of crashing the app.
    """
    if not gemini_client:
        yield (
            "**No Gemini API key found.** Copy `.env.example` to `.env`, "
            "add your `GEMINI_API_KEY`, then restart the app."
        )
        return
    try:
        for part in gemini_client.models.generate_content_stream(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        ):
            if part.text:
                yield part.text
    except Exception as e:
        yield f"\n\n**Gemini could not finish this answer.** {e}"

# ---------------------------------------------------------------------------
# SCREENS
# ---------------------------------------------------------------------------

def message_bubble(role: str, index: int):
    """A chat message wrapped in a keyed container, so CSS can style each role."""
    avatar = ":material/menu_book:" if role == "assistant" else None
    return st.container(key=f"msg_{role}_{index}").chat_message(role, avatar=avatar)


def render_welcome() -> None:
    with st.container(key="welcome"):
        ui.brand()
        copy, art = st.columns([1, 1], gap="large", vertical_alignment="center")
        with copy:
            ui.hero_copy()
            upload_area()
            show_notices()
            ui.hero_note()
        with art:
            ui.hero_art()


def render_sidebar() -> None:
    with st.sidebar:
        ui.brand()
        ui.sidebar_label("Documents", str(len(state.documents)))
        for i, (name, document) in enumerate(list(state.documents.items())):
            with st.container(key=f"doc_{i}", horizontal=True, vertical_alignment="center"):
                ui.document_row(name, document["pages"], len(document["chunk_ids"]))
                st.button(
                    "",
                    key=f"remove_{name}",
                    icon=":material/close:",
                    type="tertiary",
                    help=f"Remove {name}",
                    on_click=remove_document,
                    args=(name,),
                )
        ui.sidebar_label("Add more")
        upload_area()
        st.button(
            "Clear conversation",
            icon=":material/delete_sweep:",
            width="stretch",
            disabled=not state.chat_history,
            on_click=clear_chat,
        )


def render_chat() -> None:
    typed = st.chat_input("Ask about your documents")
    question = typed or state.pending_question
    state.pending_question = None
    show_notices()

    if not state.chat_history and not question:
        ui.ready_heading(list(state.documents))
        with st.container(key="starters"):
            for starter in STARTER_QUESTIONS:
                st.button(starter, width="stretch", on_click=ask_starter, args=(starter,))
        return

    for i, message in enumerate(state.chat_history):
        with message_bubble(message["role"], i):
            st.markdown(message["content"])
            if message.get("sources"):
                ui.source_list(message["sources"])

    if not question:
        return

    state.chat_history.append({"role": "user", "content": question})
    with message_bubble("user", len(state.chat_history) - 1):
        st.markdown(question)

    with message_bubble("assistant", len(state.chat_history)):
        with st.spinner("Finding relevant passages"):
            chunks = retrieve_chunks(state.vector_store, question, k=5)
        answer = st.write_stream(stream_answer(build_prompt(question, chunks)))
        sources = [
            {
                "name": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page_num", "unknown"),
                "text": chunk.page_content,
            }
            for chunk in chunks
        ]
        ui.source_list(sources)

    state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})
    st.rerun()  # refresh the sidebar, which was drawn before this answer existed


if state.vector_store is None:
    render_welcome()
else:
    render_sidebar()
    render_chat()
