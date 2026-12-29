import os
from copy import deepcopy
from secrets import compare_digest
from threading import Lock
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from connectors.gdrive import GoogleDrive
from embedding.embedder import Embedder
from processing.chunker import chunk_text
from processing.parser import parse_document
from search.rag import RAG
from search.store import ChunkStore


load_dotenv()
if os.getenv("APP_ENV") == "production" and not os.getenv("RAG_API_KEY"):
    raise RuntimeError("RAG_API_KEY must be configured in production")
app = FastAPI(title="Nimbus RAG", version="1.0.0")
store = ChunkStore()
store.load()
embedder = Embedder()
rag = RAG(store, embedder)
sync_lock = Lock()
sync_jobs: dict[str, dict] = {}


@app.get("/")
def index():
    return {"service": "Nimbus RAG API", "docs": "/docs", "health": "/health"}


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    source: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(store.documents), "llm_enabled": bool(os.getenv("OPENAI_API_KEY"))}


def authorize(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("RAG_API_KEY")
    if expected and (not x_api_key or not compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required")


@app.post("/sync-drive")
def sync_drive(_: None = Depends(authorize)):
    if not sync_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A Drive sync is already running")
    try:
        drive = GoogleDrive()
        files = list(drive.files())
        active_ids = {item["id"] for item in files}
        pending = ChunkStore(store.path)
        pending.documents = deepcopy(store.documents)
        updated = unchanged = empty = 0
        failed = []
        for item in files:
            metadata = {
                "file_name": item["path"], "source": "gdrive",
                "mime_type": item["mimeType"], "modified_time": item.get("modifiedTime"),
                "embedding_model": embedder.signature,
            }
            fingerprint = item.get("md5Checksum") or item.get("modifiedTime") or item.get("size", "")
            previous = pending.documents.get(item["id"], {})
            if (previous.get("metadata", {}).get("fingerprint") == fingerprint
                    and previous.get("metadata", {}).get("embedding_model") == embedder.signature):
                # Preserve the latest path after a rename while keeping its indexed vectors.
                previous["metadata"].update(metadata)
                unchanged += 1
                continue
            try:
                content = drive.download(item)
                text = parse_document(item["name"], content, item["mimeType"])
            except Exception as exc:
                failed.append({"file_name": item["path"], "error": type(exc).__name__})
                continue
            chunks = chunk_text(text)
            metadata["fingerprint"] = fingerprint
            if not chunks:
                pending.replace(item["id"], metadata, [], [])
                empty += 1
                continue
            vectors = embedder.encode(chunks)
            pending.replace(item["id"], metadata, chunks, vectors)
            updated += 1
        removed = pending.remove_missing(active_ids)
        pending.save()
        store.replace_all(pending.documents)
        return {"documents_seen": len(files), "updated": updated, "unchanged": unchanged,
                "empty": empty, "failed": failed, "removed": removed,
                "chunks_indexed": sum(len(d["chunks"]) for d in pending.documents.values())}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Drive sync failed: {type(exc).__name__}: {exc}") from exc
    finally:
        sync_lock.release()


def run_sync_job(job_id: str) -> None:
    sync_jobs[job_id] = {"status": "running"}
    try:
        result = sync_drive()
    except HTTPException as exc:
        sync_jobs[job_id] = {"status": "failed", "error": exc.detail}
    except Exception as exc:
        sync_jobs[job_id] = {"status": "failed", "error": type(exc).__name__}
    else:
        sync_jobs[job_id] = {"status": "complete", "result": result}


@app.post("/sync-drive/async", status_code=202)
def queue_sync(background: BackgroundTasks, _: None = Depends(authorize)):
    job_id = uuid4().hex
    sync_jobs[job_id] = {"status": "queued"}
    if len(sync_jobs) > 128:
        sync_jobs.pop(next(iter(sync_jobs)))
    background.add_task(run_sync_job, job_id)
    return {"job_id": job_id, "status": "queued", "status_url": f"/sync-drive/jobs/{job_id}"}


@app.get("/sync-drive/jobs/{job_id}")
def get_sync_job(job_id: str, _: None = Depends(authorize)):
    job = sync_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Sync job not found")
    return {"job_id": job_id, **job}


@app.post("/ask")
def ask(request: AskRequest, _: None = Depends(authorize)):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="query must not be blank")
    try:
        return rag.answer(query, limit=request.top_k, source=request.source)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {type(exc).__name__}: {exc}") from exc
