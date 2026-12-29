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
[retired its Llama 3.1 8B and 3.3 70B models](https://console.groq.com/docs/deprecations)
for free and developer accounts on 16 August 2026. Set `GROQ_MODEL` to change it.

## Project structure
```
app/
  ingestion/ processing/ embeddings/   PDF to vectors
  storage/ vectorstore/ retrieval/     persistence and search
  generation/ conversation/            prompts, Groq, history
  services/ api/                       business logic, routes
  evaluation/                          corpus, metrics, experiments
  main.py config.py container.py models.py exceptions.py
frontend/streamlit_app.py
tests/  data/  evaluation_results/
```

## Installation (Windows PowerShell)
```powershell
cd documind
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env      # set GROQ_API_KEY
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.
On macOS/Linux use `python3 -m venv .venv && source .venv/bin/activate` and `cp`.

The embedding model downloads from Hugging Face the first time it is used.

## Environment setup
All settings are listed in `.env.example`. Real environment variables override `.env`:
`$env:GROQ_API_KEY = "..."`. Changing chunk settings affects new uploads only; delete and
re-upload existing documents to re-chunk them.

## Run
Run both commands from the project root, in two terminals with the environment activated.
```powershell
uvicorn app.main:app --port 8000
```
```powershell
streamlit run frontend/streamlit_app.py
```
Interface: http://localhost:8501. Swagger: http://localhost:8000/docs.

## Tests
```powershell
python -m pytest
```
Tests need no Groq key and no model download. They use a bag-of-words stand-in embedder, so they
check plumbing, **not** semantic retrieval quality.

## Evaluation
The bundled set has 34 questions (single-page, multi-passage, multi-document, unanswerable) over
three fictional PDFs. Relevance is labelled by page, so different chunk sizes are comparable.

| Command | Measures | Needs key |
|---|---|---|
| `python -m app.evaluation.evaluate retrieval` | Recall@K, Precision@K, MRR | no |
| `python -m app.evaluation.evaluate experiments` | chunk size, overlap, top K, threshold, NumPy vs FAISS | no |
| `python -m app.evaluation.evaluate answers` | correctness, faithfulness, relevance, citations | yes |

Results are written to `evaluation_results/` as JSON and CSV. Answer scores come from an LLM judge
(the same model, so expect some self-preference) plus deterministic keyword, abstention and
page-citation checks. Spot-check the answers by hand. `answers` makes about 70 API calls; raise
`--delay` if you hit rate limits.

Precision@K counts empty slots as misses, so it falls as K exceeds the number of relevant chunks.

Your own documents:
```powershell
python -m app.evaluation.evaluate retrieval --dataset questions.json --docs .\my_pdfs
```
```json
[{"question": "...", "category": "single", "relevant": [["file.pdf", 3]],
  "reference": "...", "keywords": ["..."]}]
```

## API documentation
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status and retrieval defaults |
| POST | `/documents/upload` | Multipart field `files`, up to 10 |
| GET | `/documents` | List documents |
| DELETE | `/documents/{document_id}` | Delete and de-index |
| POST | `/chat` | `question`, `session_id` (UUID), optional `top_k`, `similarity_threshold`, `backend` |
| DELETE | `/chat/{session_id}` | Clear history |
| GET | `/retrieval/debug?query=...` | Ranked passages without the LLM |

Upload returns 201 if any file succeeded; check `errors` for the rest. Other codes: 400, 401,
404, 409 duplicate, 413, 422, 429, 502, 503 missing key, 504.

## Docker
```powershell
Copy-Item .env.example .env   # then set GROQ_API_KEY
docker compose up --build
docker compose down           # keeps the data volume
docker compose down -v        # deletes documents and indexes
```

## Deployment guidance
Run one API instance with a persistent disk mounted at `/app/data`. Put both services behind a
TLS reverse proxy that requires login and caps request body size. Keep the API private and inject
secrets through the host's secret manager. `APP_API_KEY` only protects the API: anyone who can
open the Streamlit page can use it, and the ports bind to localhost for that reason.

## Screenshots
_Add after running: `docs/chat.png` (cited answer), `docs/sources.png` (retrieved passages)._

## Evaluation results
**Not yet measured.** No scores are published because the project was built in an environment
without access to the embedding model or Groq. Run the three commands above and add the numbers
here with the date, model names and settings.

## Limitations
- No user accounts: **all users share one document library.** Only chat history is per session.
- Session IDs act as bearer tokens for history; history is lost on restart.
- Single process only. Do not run multiple uvicorn workers.
- No OCR; tables, figures and multi-column layouts may extract poorly.
- MiniLM truncates input at 256 tokens, so the end of a 180-word chunk of dense or technical text
  may not be embedded. Try a smaller `CHUNK_SIZE` and compare.
- MiniLM is tuned for English. The similarity threshold needs tuning on your documents.
- Exact search and a full in-memory index suit thousands of chunks, not millions.
- The upload size check runs after the request is received; enforce a limit at the proxy too.
- Prompt instructions reduce, but cannot eliminate, hallucination and prompt injection from PDFs.
- PyMuPDF is AGPL or commercially licensed. Check this before distributing or hosting.

## Future improvements
OCR, authentication with per-user libraries, hybrid keyword and vector search, re-ranking,
token-aware chunking, streaming answers, background ingestion.

## Publishing to GitHub
```powershell
git init
git add .
git status     # confirm .env and your PDFs are absent
git commit -m "Add DocuMind RAG application"
git branch -M main
git remote add origin https://github.com/<you>/documind.git
git push -u origin main
```
Create the empty repository on GitHub first.
