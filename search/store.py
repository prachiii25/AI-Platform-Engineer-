import json
import os
from pathlib import Path

import numpy as np


class ChunkStore:
    def __init__(self, path: str | None = None):
        self.path = Path(path or os.getenv("RAG_STORE_PATH", "data/store.json"))
        self.documents: dict[str, dict] = {}

    def load(self) -> None:
        if self.path.exists():
            self.documents = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.documents, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.path)

    def replace(self, doc_id: str, metadata: dict, chunks: list[str], vectors: np.ndarray) -> None:
        self.documents[doc_id] = {
            "metadata": metadata,
            "chunks": [{"text": text, "vector": vector.tolist()} for text, vector in zip(chunks, vectors)],
        }

    def remove_missing(self, active_ids: set[str]) -> int:
        missing = self.documents.keys() - active_ids
        for doc_id in missing:
            del self.documents[doc_id]
        return len(missing)

    def search(self, vector: np.ndarray, limit: int = 5, source: str | None = None) -> list[dict]:
        results = []
        for doc_id, document in self.documents.items():
            metadata = document["metadata"]
            if source and source.lower() not in metadata.get("file_name", "").lower():
                continue
            for chunk in document["chunks"]:
                stored = np.asarray(chunk["vector"], dtype=np.float32)
                score = float(np.dot(vector, stored)) if stored.shape == vector.shape else 0.0
                results.append({"text": chunk["text"], "score": score, **metadata, "doc_id": doc_id})
        return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]
