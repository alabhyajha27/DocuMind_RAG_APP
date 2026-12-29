# DocuMind – Intelligent PDF Research Assistant

Upload PDFs, ask questions in plain language, and get answers that cite the document and page.
The RAG pipeline is written directly with NumPy, Sentence Transformers and FAISS (no LangChain).

## Problem statement
Finding one fact across several long PDFs is slow, and a general chatbot can answer confidently
without evidence. DocuMind retrieves passages first, asks the model to answer only from them, and
shows those passages so you can check.

## Key features
- Multi-PDF upload with validation, duplicate, corrupted and scanned-file detection
- Page-aware overlapping chunks
- NumPy (baseline) and FAISS (alternative) exact cosine search
- Cited answers, honest "not found" replies, follow-up questions per session
- SQLite persistence that survives restarts without re-embedding
- FastAPI backend, Streamlit interface, evaluation suite, Docker

## Architecture
```mermaid
flowchart LR
    UI[Streamlit] -->|HTTP| API[FastAPI]
    API --> DS[Document service]
    API --> CS[Chat service]
    DS --> X[PyMuPDF, cleaner, chunker] --> E[MiniLM embeddings]
    E --> M[Vector store manager]
    M --> DB[(SQLite: text + vectors)]
    M --> N[NumPy]
    M --> F[(FAISS index)]
    CS --> R[Retriever] --> M
    CS --> H[Session history]
    CS --> G[Groq LLM]
```

## RAG pipeline
1. **Validate** the extension, PDF signature, size and page count.
2. **Extract and clean** text page by page.
3. **Chunk** each page into 180-word windows with 40-word overlap. Chunks never cross pages.
4. **Embed** with `all-MiniLM-L6-v2` into normalised 384-dimension vectors.
5. **Store** chunks and vectors in SQLite; FAISS is a derived index that is rebuilt if it disagrees.
6. **Rewrite follow-ups** into a standalone query using the session history.
7. **Retrieve** the top K chunks above the similarity threshold.
8. **Generate** from a context limited to `MAX_CONTEXT_WORDS`. If nothing passes the threshold,
   the model is not called.
9. **Validate citations**: labels that match no retrieved passage are removed.

Citation validation proves a label refers to a real passage, not that the passage supports the
sentence. Use the answer evaluation and the displayed passages for that.

## Technology stack
Python 3.11+, PyMuPDF, Sentence Transformers, NumPy, FAISS, Groq, FastAPI, Pydantic, Streamlit,
SQLite, Pytest, Docker.

**Model note:** the default is `openai/gpt-oss-120b`. Groq

## Run
Run both commands from the project root, in two terminals with the environment activated.
```powershell
uvicorn app.main:app --port 8000
```
```powershell
streamlit run frontend/streamlit_app.py
```
Interface: http://localhost:8501. Swagger: http://localhost:8000/docs.

b first.
