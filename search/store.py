import json
import os
from pathlib import Path

import faiss
import numpy as np


class ChunkStore:
    def __init__(self, path: str | None = None):
        self.path = Path(path or os.getenv("RAG_STORE_PATH", "data/store.json"))
        self.documents: dict[str, dict] = {}
        self.version = 0
        self._dirty = True
        self._indices: dict[int, tuple[faiss.IndexFlatIP, list[dict]]] = {}

    def load(self) -> None:
        if self.path.exists():
            self.documents = json.loads(self.path.read_text(encoding="utf-8"))
        self.version += 1
        self._dirty = True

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
        self.version += 1
        self._dirty = True

    def replace_all(self, documents: dict[str, dict]) -> None:
        self.documents = documents
        self.version += 1
        self._dirty = True

    def remove_missing(self, active_ids: set[str]) -> int:
        missing = self.documents.keys() - active_ids
        for doc_id in missing:
            del self.documents[doc_id]
        if missing:
            self.version += 1
            self._dirty = True
        return len(missing)

    def rebuild(self) -> None:
        grouped: dict[int, tuple[list[np.ndarray], list[dict]]] = {}
        for doc_id, document in self.documents.items():
            for chunk in document["chunks"]:
                vector = np.asarray(chunk["vector"], dtype=np.float32)
                if vector.size:
                    vectors, refs = grouped.setdefault(vector.size, ([], []))
                    vectors.append(vector)
                    refs.append({"text": chunk["text"], **document["metadata"], "doc_id": doc_id})
        self._indices = {}
        for dimension, (vectors, refs) in grouped.items():
            index = faiss.IndexFlatIP(dimension)
            index.add(np.ascontiguousarray(vectors, dtype=np.float32))
            self._indices[dimension] = (index, refs)
        self._dirty = False

    def search(self, vector: np.ndarray, limit: int = 5, source: str | None = None) -> list[dict]:
        if self._dirty:
            self.rebuild()
        entry = self._indices.get(vector.size)
        if not entry or limit < 1:
            return []
        index, refs = entry
        scores, rows = index.search(np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32), index.ntotal)
        results = [
            {"score": float(score), **refs[row]}
            for score, row in zip(scores[0], rows[0])
            if row >= 0 and (not source or source.lower() in refs[row].get("file_name", "").lower())
        ]
        return results[:limit]
