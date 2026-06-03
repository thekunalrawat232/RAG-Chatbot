# RAG PDF Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload PDF documents and ask natural-language questions about their content. It uses a local embedding model for semantic search and Google Gemini for answer generation.

## Live Demo

**[Click here to try the app](https://kunalrawat-rag-chatbot.streamlit.app/)**

Or visit: https://kunalrawat-rag-chatbot.streamlit.app/

---

## Architecture Overview

```
PDF files
   │
   ▼
pdfplumber  ──►  page text
   │
   ▼
LangChain RecursiveCharacterTextSplitter  ──►  overlapping chunks (800 chars / 100 overlap)
   │
   ▼
sentence-transformers all-MiniLM-L6-v2  ──►  384-dim embeddings
   │
   ▼
FAISS vector index  ◄──────────────────────────────────────┐
   │                                                        │
   │  similarity_search(question, k=5)                      │
   ▼                                                        │
Top-k relevant chunks                                 persisted in
   │                                               Streamlit session state
   ▼
Gemini 2.5 Flash  ──►  cited answer  ──►  chat UI
```

---

## Requirements

- Python 3.10 or newer
- A free Google Gemini API key (see below)
- ~2 GB disk space for the PyTorch + sentence-transformers model download

---

## Setup

### 1. Clone or copy the project

```bash
# If you cloned a repository:
git clone <repo-url>
cd "RAG Chatbot"

# Or navigate to the folder you already have:
cd "/home/fiftyfive/Desktop/RAG Chatbot"
```

### 2. Create and activate a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note for GPU users:** replace `torch>=2.3.0` in `requirements.txt` with the
> appropriate CUDA-enabled wheel from https://pytorch.org/get-started/locally/

### 4. Configure your API key

```bash
cp .env.example .env
```

Open `.env` in any text editor and replace the placeholder:

```
GEMINI_API_KEY=your_actual_key_here
```

---

## Getting a Gemini API Key

1. Go to **Google AI Studio**: https://aistudio.google.com/
2. Sign in with your Google account.
3. Click **"Get API key"** → **"Create API key"**.
4. Copy the key and paste it into your `.env` file.

The free tier of the Gemini API is sufficient for personal use.

---

## Running the App

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`).
Open it in your browser.

---

## Usage

1. **Upload PDFs** – Use the sidebar panel on the left to upload one or more PDF files.
   The app will parse, chunk, embed, and index them (a spinner shows progress).

2. **Ask questions** – Type your question in the chat box at the bottom of the page and press Enter.

3. **Read the answer** – The chatbot responds with an answer that cites the page numbers it sourced from.
   Expand **"Source chunks used"** under any answer to inspect the raw retrieved text.

4. **Clear the chat** – Click **"Clear Chat"** in the sidebar to reset the conversation
   (the PDF index is preserved; you do not need to re-upload).

5. **Switch documents** – Upload a new set of PDFs at any time; the index and chat history
   will reset automatically.

---

## Project Structure

```
RAG Chatbot/
├── app.py              # Streamlit UI and Gemini integration
├── rag_pipeline.py     # PDF parsing, chunking, embedding, retrieval
├── requirements.txt    # Python dependencies
├── .env.example        # API key template
└── README.md           # This file
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `GEMINI_API_KEY is not set` error | Ensure `.env` exists and contains your key |
| `No extractable text` warning | The PDF may be scanned; use an OCR tool first |
| Slow first run | The sentence-transformers model is downloading (~80 MB) |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside your virtualenv |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502` |

---
<img width="1848" height="966" alt="image" src="https://github.com/user-attachments/assets/1446aa13-4e1c-42b4-a621-3a05b5eb74f4" />

