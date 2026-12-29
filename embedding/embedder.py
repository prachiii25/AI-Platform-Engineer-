import os

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class Embedder:
    """OpenAI embeddings when configured, with a deterministic local fallback."""

    def __init__(self):
        self.model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.client = None
        if os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            self.client = OpenAI()
        # shortcut: local hashed vectors are lexical, upgrade to a semantic model when API access is available.
        self.local = HashingVectorizer(n_features=1 << 12, alternate_sign=False, norm="l2", ngram_range=(1, 2))

    @property
    def signature(self) -> str:
        return self.model if self.client else "local-hashing-4096-v1"

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self.client:
            response = self.client.embeddings.create(model=self.model, input=texts)
            return np.asarray([item.embedding for item in response.data], dtype=np.float32)
        return normalize(self.local.transform(texts), norm="l2").toarray().astype(np.float32)
