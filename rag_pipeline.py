"""
rag_pipeline.py
---------------
Core RAG (Retrieval-Augmented Generation) pipeline for the PDF chatbot.

Responsibilities:
  1. Parse PDF files into page-level text using pdfplumber.
  2. Split the extracted text into overlapping chunks using LangChain's
     RecursiveCharacterTextSplitter.
  3. Embed those chunks with the sentence-transformers "all-MiniLM-L6-v2" model
     and store them in a FAISS vector index.
  4. Retrieve the most semantically-relevant chunks for a user query.
"""

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


# ---------------------------------------------------------------------------
# 1. PDF PARSING
# ---------------------------------------------------------------------------

def parse_pdf(file_path: str) -> list[dict]:
    """
    Extract text from every page of a PDF file.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to the PDF file.

    Returns
    -------
    list[dict]
        A list of dictionaries, one per page, with keys:
          - "text"     : the raw text extracted from that page (str)
          - "page_num" : 1-based page number (int)

    Notes
    -----
    Pages that yield no extractable text (e.g. scanned images without OCR)
    are silently skipped.
    """
    pages = []

    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            # extract_text() returns None for image-only pages
            text = page.extract_text()
            if text and text.strip():
                pages.append({
                    "text": text.strip(),
                    "page_num": i + 1,  # convert to 1-based index
                })

    return pages


# ---------------------------------------------------------------------------
# 2. CHUNKING
# ---------------------------------------------------------------------------

def chunk_documents(docs: list[dict]) -> list[Document]:
    """
    Split page-level text dictionaries into smaller, overlapping LangChain
    Document chunks suitable for embedding.

    Parameters
    ----------
    docs : list[dict]
        Output of parse_pdf() – each dict has "text" and "page_num".

    Returns
    -------
    list[Document]
        LangChain Document objects whose metadata preserves the source page
        number so answers can later cite it.

    Configuration
    -------------
    chunk_size    = 800 characters  – balances context richness vs. noise.
    chunk_overlap = 100 characters  – prevents important sentences from being
                                      cut across chunk boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        # Prefer splitting on paragraph / sentence boundaries before characters
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []

    for doc in docs:
        # Split the raw page text into sub-chunks
        chunks = splitter.split_text(doc["text"])

        for chunk in chunks:
            # Attach page metadata so we can display source page numbers later
            all_chunks.append(
                Document(
                    page_content=chunk,
                    metadata={"page_num": doc["page_num"]},
                )
            )

    return all_chunks


# ---------------------------------------------------------------------------
# 3. VECTOR STORE CONSTRUCTION
# ---------------------------------------------------------------------------

def build_vector_store(chunks: list[Document]) -> FAISS:
    """
    Embed text chunks with a local sentence-transformers model and store
    the resulting vectors in a FAISS index for fast similarity search.

    Parameters
    ----------
    chunks : list[Document]
        Output of chunk_documents().

    Returns
    -------
    FAISS
        A LangChain-wrapped FAISS vector store ready for similarity queries.

    Model
    -----
    "all-MiniLM-L6-v2" is a compact (80 MB) but highly capable model that
    produces 384-dimensional embeddings.  It runs on CPU without a GPU.
    """
    # Initialise the embedding model (downloaded on first use, then cached)
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        # Encode on CPU; set device="cuda" if a GPU is available
        model_kwargs={"device": "cpu"},
        # Normalise embeddings so cosine similarity == dot-product similarity
        encode_kwargs={"normalize_embeddings": True},
    )

    # Build the FAISS index from the document chunks + their embeddings
    vector_store = FAISS.from_documents(chunks, embedding_model)

    return vector_store


# ---------------------------------------------------------------------------
# 4. RETRIEVAL
# ---------------------------------------------------------------------------

def retrieve_chunks(
    vector_store: FAISS,
    query: str,
    k: int = 5,
) -> list[Document]:
    """
    Find the k most semantically similar chunks to the user's query.

    Parameters
    ----------
    vector_store : FAISS
        The FAISS index built by build_vector_store().
    query : str
        The user's natural-language question.
    k : int, optional
        Number of top chunks to retrieve (default 5).

    Returns
    -------
    list[Document]
        Up to k Document objects, ranked by cosine similarity (highest first).
        Each Document carries the "page_num" metadata key.
    """
    results = vector_store.similarity_search(query, k=k)
    return results
