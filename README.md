# Nimbus RAG

A FastAPI service that syncs supported files from a Google Drive folder, indexes their text, and answers questions with document sources.

## Deployment

The service is live on Render:

- **API:** [https://nimbus-rag-qx20.onrender.com](https://nimbus-rag-qx20.onrender.com)
- **Interactive API docs:** [https://nimbus-rag-qx20.onrender.com/docs](https://nimbus-rag-qx20.onrender.com/docs)
- **Health:** [https://nimbus-rag-qx20.onrender.com/health](https://nimbus-rag-qx20.onrender.com/health)

The hosted API is running, but it has no synced documents yet. Its health endpoint currently reports `documents: 0` and `llm_enabled: false`. Finish the Drive settings below before using `/sync-drive`; add an OpenAI key to enable generated answers.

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

The Nimbus sample-data instructions list questions such as:

- What is our refund policy?
- How many earned leaves does an intern get?
- What is the hotel limit for grade G7 in a Tier 2 city?
- What does SOP-SEC-014 cover?
- What are the payment terms with Kaveri Logistics?

These are actual answer outputs from the supplied `sync_changes/Refund_Policy.pdf`, indexed locally under the Drive path `Policies/Refund_Policy.pdf` using the hashing fallback for this local check:

| Question | Answer | Source |
| --- | --- | --- |
| How many days after delivery can customers request a refund? | Customers may request a refund within 10 days of delivery. | `Policies/Refund_Policy.pdf` |
| What refund conditions apply to items? | Items must be unused and in original packaging. | `Policies/Refund_Policy.pdf` |
| How quickly are approved refunds paid? | Approved refunds are paid to the original payment method within 7 working days. | `Policies/Refund_Policy.pdf` |
| Is there a restocking fee? | Restocking fee: none. | `Policies/Refund_Policy.pdf` |
| What is the CEO salary? | I couldn't find relevant information in the synced documents. | No source |

The sample file was provided for this assignment. The complete original `drive_upload/` set was not included, so these examples cover only the supplied refund policy.

The supplied sample-data folder contains the sync-change instructions and replacement refund PDF, but not the original `drive_upload/` files. Upload the complete Nimbus dataset to Drive to run the sample questions; the provided replacement file is intended for testing update behavior after the initial upload.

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
