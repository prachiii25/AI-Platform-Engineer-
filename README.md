# Nimbus RAG

A FastAPI service that syncs supported files from a Google Drive folder, indexes their text, and answers questions with document sources.

## Deployment

The service is live on Render:

- **API:** [https://nimbus-rag-qx20.onrender.com](https://nimbus-rag-qx20.onrender.com)
- **Interactive API docs:** [https://nimbus-rag-qx20.onrender.com/docs](https://nimbus-rag-qx20.onrender.com/docs)
- **Health:** [https://nimbus-rag-qx20.onrender.com/health](https://nimbus-rag-qx20.onrender.com/health)

The hosted API is running, but it has no synced documents yet. Finish the Drive settings below before using `/sync-drive` or asking questions about Nimbus documents.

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

Optionally set `OPENAI_API_KEY` to use OpenAI embeddings and chat answers. Without a key, the app uses deterministic local hashed text vectors and returns the best matching sentences as a grounded extractive answer. The local mode needs no model download or API credentials.

For a public deployment, set a long random `RAG_API_KEY` in the host's secret settings. The container runs in production mode and refuses to start without it; `/ask` and `/sync-drive` require the `X-API-Key` header. Keep the Google service-account key in the host's secret-file or secret-manager feature, never in the image or Git.

Start the API; it loads `.env` automatically:

```bash
uvicorn api.main:app --reload
```

## API

### Sync Drive

```bash
curl -X POST http://localhost:8000/sync-drive
```

The sync walks the configured folder and its subfolders, supports PDFs, Google Docs, DOCX, and plain text, and stores chunks and vectors in `data/store.json`. Repeated syncs skip unchanged files, reindex updated files, preserve file IDs across renames, and remove files that are no longer present (including trashed files).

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
- `embedding/embedder.py`: OpenAI embeddings or local hashed vectors.
- `search/store.py`, `search/rag.py`: persistent vector search and grounded response generation.
- `api/main.py`: `/sync-drive`, `/ask`, and `/health` endpoints.

## Sample questions

The Nimbus sample-data instructions list questions such as:

- What is our refund policy?
- How many earned leaves does an intern get?
- What is the hotel limit for grade G7 in a Tier 2 city?
- What does SOP-SEC-014 cover?
- What are the payment terms with Kaveri Logistics?

Example for the supplied replacement refund policy (after syncing it into the Drive `Policies` folder):

```json
{
  "answer": "Customers may request a refund within 10 days of delivery. Items must be unused and in original packaging; perishable goods and gift cards are not refundable. Approved refunds go to the original payment method within 7 working days. [Policies/Refund_Policy.pdf]",
  "sources": ["Policies/Refund_Policy.pdf"],
  "contexts": [{"file_name": "Policies/Refund_Policy.pdf", "score": 0.72, "text": "Customers may request a refund within 10 days of delivery..."}]
}
```

Similarity scores depend on the selected embedding backend, so the score above illustrates the response shape.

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
