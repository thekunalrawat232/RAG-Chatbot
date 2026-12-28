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
Gemini 3.5 Flash-Lite  ──►  cited answer  ──►  chat UI
```

---

## Requirements

- Python 3.11 or newer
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

1. **Upload PDFs** – Drop one or more PDF files on the welcome screen.
   The app parses, chunks, embeds, and indexes them.

2. **Ask questions** – Type a question in the box at the bottom, or pick a starter question.

3. **Check the answer** – Answers stream in and cite the page numbers they came from.
   Expand the **passages** row under any answer to read the retrieved text, with its file and page.

4. **Manage documents** – Add more PDFs or remove one from the sidebar at any time; the
   conversation is kept. Removing the last document returns you to the welcome screen.

5. **Start over** – Click **Clear conversation** in the sidebar. Your documents stay indexed.

---

## Project Structure

```
RAG Chatbot/
├── app.py              # Streamlit app flow and Gemini integration
├── ui.py               # Presentation helpers (markup only)
├── assets/             # Stylesheet, logo and illustration
├── .streamlit/         # Theme and server settings
├── rag_pipeline.py     # PDF parsing, chunking, embedding, retrieval
├── requirements.txt    # Python dependencies
├── .env.example        # API key template
└── README.md           # This file
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No Gemini API key found` message | Ensure `.env` exists and contains your key |
| `has no readable text` warning | The PDF may be scanned; use an OCR tool first |
| Slow first run | The sentence-transformers model is downloading (~80 MB) |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside your virtualenv |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502` |

---
![PDF Chat welcome screen](assets/screenshot.png)
