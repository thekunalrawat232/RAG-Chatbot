"""
app.py
------
Streamlit front-end for the RAG PDF Chatbot.

Flow:
  1. User uploads one or more PDF files in the sidebar.
  2. The app parses, chunks, embeds, and indexes them (shown with a spinner).
  3. The resulting FAISS vector store is persisted in Streamlit session state
     so it is NOT re-built on every page interaction.
  4. The user types a question; the app retrieves the top-k relevant chunks,
     builds a prompt that instructs Gemini to cite page numbers, and streams
     the answer back into the chat window.
  5. Full chat history is stored in session state and rendered on every run.
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from google import genai

from rag_pipeline import parse_pdf, chunk_documents, build_vector_store, retrieve_chunks

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# ---------------------------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------------------

st.markdown("""
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0">
<style>
/* ── Variables ─────────────────────────────────────────── */
:root {
    --bg:        #0f0f13;
    --surface:   #17171d;
    --surface2:  #1e1e27;
    --border:    #2c2c3a;
    --accent:    #6366f1;
    --accent-lo: rgba(99,102,241,0.15);
    --text:      #e8eaf0;
    --muted:     #5a6070;
    --radius:    12px;
}

/* ── Strip Streamlit chrome ────────────────────────────── */
#MainMenu, footer,
[data-testid="stHeader"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }

/* ── Background ────────────────────────────────────────── */
.stApp, .stApp > div { background: var(--bg) !important; }

/* ── Main content padding ──────────────────────────────── */
.block-container {
    padding-top: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 860px !important;
}

/* ── Mobile — sidebar toggle button ────────────────────── */
[data-testid="stSidebarCollapsedControl"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}

/* ── Responsive breakpoints ─────────────────────────────── */
@media (max-width: 768px) {
    /* Full-width content, tighter padding */
    .block-container {
        padding-top: 1rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        max-width: 100% !important;
    }

    /* Smaller header on phones */
    .block-container h1 {
        font-size: 1.2rem !important;
    }

    /* Chat messages take full width */
    [data-testid="stChatMessage"] {
        padding: 0.25rem 0 !important;
    }

    /* Chat input sticks above keyboard nicely */
    [data-testid="stChatInput"] textarea {
        font-size: 1rem !important;  /* prevents iOS zoom-on-focus */
    }

    /* Sidebar fills screen width when open on mobile */
    [data-testid="stSidebar"] {
        width: 85vw !important;
        min-width: 260px !important;
        max-width: 360px !important;
    }
}

/* ── Sidebar ───────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.5rem 1rem !important;
}

/* ── File uploader ─────────────────────────────────────── */
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface2) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent) !important;
    background: var(--accent-lo) !important;
}
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] span {
    color: var(--muted) !important;
    font-size: 0.82rem !important;
}
[data-testid="stFileUploaderDropzone"] svg { stroke: var(--muted) !important; }

/* Uploaded file pills */
[data-testid="stFileUploaderFile"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-size: 0.8rem !important;
}

/* ── Buttons ───────────────────────────────────────────── */
.stButton > button {
    background: transparent !important;
    color: var(--muted) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    transition: all 0.15s !important;
    width: 100% !important;
}
.stButton > button:hover {
    border-color: var(--accent) !important;
    color: var(--text) !important;
    background: var(--accent-lo) !important;
}

/* ── Divider ───────────────────────────────────────────── */
hr { border-color: var(--border) !important; }

/* ── Chat messages ─────────────────────────────────────── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.5rem 0 !important;
    gap: 0.75rem !important;
}
/* User bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stChatMessageContent,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) > div:last-child {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-left: 2px solid var(--accent) !important;
    border-radius: var(--radius) !important;
    padding: 0.85rem 1rem !important;
    color: var(--text) !important;
}
/* Assistant bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stChatMessageContent,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) > div:last-child {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-left: 2px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 0.85rem 1rem !important;
    color: var(--text) !important;
}

/* ── Chat input bar ────────────────────────────────────── */
[data-testid="stChatInput"] textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    font-size: 0.92rem !important;
    caret-color: var(--accent) !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-lo) !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; }

/* ── Expander ──────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    font-weight: 600 !important;
}

/* ── Alerts ────────────────────────────────────────────── */
[data-testid="stAlert"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--muted) !important;
    font-size: 0.83rem !important;
}

/* ── Scrollbar ─────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:

    # App identity
    st.markdown("""
    <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:1.5rem;">
        <div style="width:32px;height:32px;background:#6366f1;border-radius:8px;
                    display:flex;align-items:center;justify-content:center;
                    font-size:1rem;flex-shrink:0;">📄</div>
        <div>
            <div style="font-size:0.9rem;font-weight:700;color:#e8eaf0;
                        letter-spacing:-0.01em;line-height:1.2;">RAG Chatbot</div>
            <div style="font-size:0.68rem;color:#5a6070;letter-spacing:0.03em;">
                Gemini · FAISS · MiniLM</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Section label
    st.markdown("""
    <p style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;
              text-transform:uppercase;color:#5a6070;margin:0 0 0.5rem;">
        Documents
    </p>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        label="PDF upload",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    # Processing logic
    if uploaded_files:
        new_file_names = [f.name for f in uploaded_files]
        files_changed = set(new_file_names) != set(st.session_state.processed_files)

        if files_changed:
            with st.spinner("Indexing…"):
                all_chunks = []
                for uploaded_file in uploaded_files:
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name
                        pages = parse_pdf(tmp_path)
                        if not pages:
                            st.warning(f"No text in **{uploaded_file.name}**.")
                            continue
                        all_chunks.extend(chunk_documents(pages))
                    except Exception as e:
                        st.error(f"**{uploaded_file.name}:** {e}")
                    finally:
                        if tmp_path is not None:
                            os.unlink(tmp_path)

                if all_chunks:
                    st.session_state.vector_store = build_vector_store(all_chunks)
                    st.session_state.processed_files = new_file_names
                    st.session_state.chat_history = []
                    st.success(f"✓ {len(all_chunks)} chunks indexed")

    # Indexed files list
    if st.session_state.processed_files:
        st.markdown("""
        <p style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;
                  text-transform:uppercase;color:#5a6070;margin:1rem 0 0.4rem;">
            Indexed
        </p>
        """, unsafe_allow_html=True)
        for name in st.session_state.processed_files:
            display = name if len(name) <= 28 else name[:25] + "…"
            st.markdown(
                f'<div style="font-size:0.75rem;color:#c4c8d4;padding:0.35rem 0.6rem;'
                f'background:#1e1e27;border:1px solid #2c2c3a;border-radius:6px;'
                f'margin-bottom:0.25rem;display:flex;align-items:center;gap:0.4rem;">'
                f'<span style="color:#6366f1;font-size:0.8rem;">●</span>{display}</div>',
                unsafe_allow_html=True,
            )

    # Spacer + clear button
    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ---------------------------------------------------------------------------
# MAIN AREA — HEADER
# ---------------------------------------------------------------------------

st.markdown("""
<div style="margin-bottom:1.5rem;">
    <h1 style="margin:0;font-size:clamp(1.2rem,4vw,1.6rem);font-weight:800;
               color:#e8eaf0;letter-spacing:-0.03em;line-height:1.2;">
        PDF Chat
    </h1>
    <p style="margin:0.3rem 0 0;font-size:clamp(0.75rem,2.5vw,0.83rem);color:#5a6070;">
        Ask questions about your documents — answers include page citations.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# CHAT HISTORY
# ---------------------------------------------------------------------------

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------------------------------
# EMPTY STATE
# ---------------------------------------------------------------------------

if st.session_state.vector_store is None and not st.session_state.chat_history:
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;
                justify-content:center;padding:clamp(2rem,10vw,5rem) 1rem;
                text-align:center;">
        <div style="width:56px;height:56px;background:#1e1e27;border:1px solid #2c2c3a;
                    border-radius:14px;display:flex;align-items:center;
                    justify-content:center;font-size:1.6rem;margin-bottom:1.25rem;">
            📄
        </div>
        <p style="font-size:clamp(0.9rem,3vw,1rem);font-weight:600;
                  color:#c4c8d4;margin:0 0 0.4rem;">
            No documents loaded
        </p>
        <p style="font-size:clamp(0.75rem,2.5vw,0.82rem);color:#5a6070;
                  margin:0;max-width:280px;line-height:1.6;">
            Tap the <strong style="color:#c4c8d4;">&nbsp;›&nbsp;</strong> arrow
            (top-left) to open the sidebar and upload a PDF.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# HELPERS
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
    for i, doc in enumerate(context_chunks, start=1):
        page = doc.metadata.get("page_num", "unknown")
        context_parts.append(f"[Chunk {i} | Page {page}]\n{doc.page_content}")

    context_text = "\n\n---\n\n".join(context_parts)

    return f"""You are a helpful assistant that answers questions strictly based on the provided document excerpts.

INSTRUCTIONS:
- Answer the question using ONLY the information in the context below.
- If the answer is not found in the context, say "I could not find this information in the uploaded documents."
- Always cite the page number(s) you used (e.g., "According to page 3, …").
- Be concise but thorough.

CONTEXT FROM DOCUMENTS:
{context_text}

QUESTION:
{question}

ANSWER:"""


def ask_gemini(prompt: str) -> str:
    """
    Send the prompt to the Gemini 2.5 Flash model and return the text response.

    Parameters
    ----------
    prompt : str
        The fully-assembled RAG prompt.

    Returns
    -------
    str
        The model's text answer, or an error message string.
    """
    if not gemini_client:
        return (
            "**Error:** `GEMINI_API_KEY` is not set. "
            "Copy `.env.example` to `.env` and add your key."
        )
    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"**Gemini API error:** {e}"


# ---------------------------------------------------------------------------
# CHAT INPUT + RESPONSE
# ---------------------------------------------------------------------------

user_input = st.chat_input(
    placeholder="Ask a question about your documents…",
    disabled=(st.session_state.vector_store is None),
)

if user_input:
    if st.session_state.vector_store is None:
        st.error("Upload at least one PDF before asking questions.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.spinner("Searching documents…"):
        relevant_chunks = retrieve_chunks(st.session_state.vector_store, user_input, k=5)

    with st.spinner("Generating answer…"):
        answer = ask_gemini(build_prompt(user_input, relevant_chunks))

    with st.chat_message("assistant"):
        st.markdown(answer)
        with st.expander("Source chunks"):
            for i, doc in enumerate(relevant_chunks, start=1):
                page = doc.metadata.get("page_num", "unknown")
                st.markdown(f"**Chunk {i} — Page {page}**")
                st.text(doc.page_content)
                st.divider()

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
