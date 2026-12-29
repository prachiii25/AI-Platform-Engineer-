# Nimbus RAG

A FastAPI service that syncs supported files from a Google Drive folder, indexes their text, and answers questions with document sources.

## Deployment

The service is live on Render:

- **API:** [https://nimbus-rag-qx20.onrender.com](https://nimbus-rag-qx20.onrender.com)
- **Interactive API docs:** [https://nimbus-rag-qx20.onrender.com/docs](https://nimbus-rag-qx20.onrender.com/docs)
- **Health:** [https://nimbus-rag-qx20.onrender.com/health](https://nimbus-rag-qx20.onrender.com/health)

The hosted API is running. The last verified health response reported `documents: 0` and `llm_enabled: false`; hosted Drive sync and generated answers still need credentials and a successful end-to-end check. The provided service-account project currently needs the Google Drive API enabled before sync can run.

The public service requires `X-API-Key` on `/ask` and `/sync-drive`; Render generates the key and keeps it in the service environment. To enable Drive sync, add `DRIVE_FOLDER_ID` and a Render secret file containing the service account JSON at `/etc/secrets/service_account.json`, then set `GOOGLE_APPLICATION_CREDENTIALS=/etc/secrets/service_account.json`. The service account's Google Cloud project must have the Drive API enabled and the target folder shared with its email.

The free Render instance can spin down while idle and has ephemeral storage, so indexed chunks must be synced again after a restart. See [Render's free instance limits](https://render.com/docs/free).

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Create a Google Cloud service account, enable the Drive API, download its JSON key to `service_account.json`, and share the Drive folder with the service account email as a Viewer. Set `DRIVE_FOLDER_ID` in `.env` to that folder's ID. The service account file and `.env` are ignored by git. The Drive connector reads only.

Set `OPENAI_API_KEY` in the host's secret settings to use OpenAI embeddings and LLM-generated answers. Without it, the app uses SentenceTransformers (`all-MiniLM-L6-v2`) for semantic retrieval and returns matching sentences as a grounded extractive answer. Set `EMBEDDING_BACKEND=hashing` only for a lightweight lexical fallback.

SentenceTransformers downloads its model on first use. The first sync or query can take longer while the model is downloaded and loaded.

For a public deployment, set a long random `RAG_API_KEY` in the host's secret settings. The container runs in production mode and refuses to start without it; `/ask` and `/sync-drive` require the `X-API-Key` header. Keep the Google service-account key in the host's secret-file or secret-manager feature, never in the image or Git.

Start the API; it loads `.env` automatically:

```bash
uvicorn api.main:app --reload
```

## API

### Sync Drive

```bash
curl -X POST http://localhost:8000/sync-drive -H 'X-API-Key: your-rag-api-key'
```

The sync walks the configured folder and its subfolders, supports PDFs, Google Docs, DOCX, and plain text, and stores chunks and vectors in `data/store.json`. FAISS indexes the vectors in memory when the store loads. Repeated syncs skip unchanged files, reindex updated files, preserve file IDs across renames, and remove files that are no longer present (including trashed files).

For larger folders, `POST /sync-drive/async` returns a job ID immediately. Poll its `status_url` with `GET` until the job is `complete` or `failed`. Job state is kept in memory and disappears when the service restarts.

### Ask

```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-rag-api-key' \
  -d '{"query":"What is our refund policy?","top_k":5}'
```

Optional `source` filters results by filename. The response includes an answer, unique source filenames, and ranked context snippets with similarity scores. `GET /health` reports the indexed document count and whether OpenAI is enabled. Interactive API docs are at `/docs`.

## Architecture

- `connectors/gdrive.py`: read-only recursive Drive listing, downloads, and Google Docs export.
- `processing/parser.py`, `processing/chunker.py`: text extraction, cleanup, and overlapping paragraph-aware chunks.
- `embedding/embedder.py`: OpenAI or SentenceTransformers semantic embeddings, with a hashing fallback.
- `search/store.py`, `search/rag.py`: JSON persistence, FAISS similarity search, bounded in-memory answer caching, and grounded response generation.
- `api/main.py`: `/sync-drive`, `/ask`, `/health`, and root endpoints.

## Sample questions

These outputs were checked against the provided `drive_upload/` files locally with `EMBEDDING_BACKEND=hashing`. The dataset has 16 files: 12 indexed, 2 empty or without extractable text, and 2 PDF parse failures (locked and corrupt). The FAISS index contained 40 chunks. This verifies local retrieval and extractive fallback behavior; it does not verify OpenAI-generated answers or Google Drive sync.

| Question | Answer | Source |
| --- | --- | --- |
| How many earned leaves does an intern get? | Employment type: Intern \| Earned leave days: 6 \| Casual: 4 \| Sick: 4 | `HR/Leave_Policy.docx` |
| What is the hotel limit for grade G7 in a Tier 2 city? | Grade and city tier: G7, Tier 3 \| Hotel (INR): 6150 \| Meals (INR): 1400 \| Local travel (INR): 980; G7, Tier 2 \| Hotel (INR): 6400 \| Meals (INR): 1450 \| Local travel (INR): 1020; G7, Tier 1 \| Hotel (INR): 6650 \| Meals (INR): 1500 \| Local travel (INR): 1060 | `Policies/Travel_Expense_Policy.pdf` |
| What does SOP-SEC-014 cover? | SOP-SEC-014: Laptop loss and security incidents | `SOPs/IT_Security_SOP.txt` |
| What must employees declare as a gift? | Employees must declare any gift worth more than INR 2,000 within 5 working days. | `Policies/Compliance_Policy.docx` |
| What is the color of the moonbase flag? | I couldn't find relevant information in the synced documents. | No source |

The hashing fallback is intended for lightweight local checks; configure `OPENAI_API_KEY` to use OpenAI embeddings and generated answers.

## Container

Build and run locally with a persistent data directory and a read-only mount for the service-account key:

```bash
docker build -t nimbus-rag .
docker run --env-file .env -p 8000:8000 \
  -v "$PWD/data:/app/data" \
  -v "$PWD/service_account.json:/run/secrets/service_account.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/run/secrets/service_account.json \
  nimbus-rag
```

The image excludes `.env`, credentials, and indexed data. Configure the same environment values and a persistent volume in your hosting provider before syncing Drive.
