import os

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class Embedder:
    """OpenAI embeddings, SentenceTransformers, or a deterministic lexical fallback."""

    def __init__(self):
        self.model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.sentence_model_name = os.getenv("SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.backend = "openai" if os.getenv("OPENAI_API_KEY") else os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
        self.client = None
        self.sentence_model = None
        self.local = None
        if self.backend == "openai":
            from openai import OpenAI
            self.client = OpenAI()
        elif self.backend == "sentence-transformers":
            pass  # Load the model on first use so health checks stay fast.
        elif self.backend == "hashing":
            self.local = HashingVectorizer(n_features=1 << 12, alternate_sign=False, norm="l2", ngram_range=(1, 2), stop_words="english")
        else:
            raise ValueError("EMBEDDING_BACKEND must be 'sentence-transformers' or 'hashing'")

    @property
    def signature(self) -> str:
        if self.backend == "openai":
            return f"openai:{self.model}"
        if self.backend == "sentence-transformers":
            return f"sentence-transformers:{self.sentence_model_name}"
        return "local-hashing-4096-v1"

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self.client:
            response = self.client.embeddings.create(model=self.model, input=texts)
            return np.asarray([item.embedding for item in response.data], dtype=np.float32)
        if self.backend == "sentence-transformers":
            if self.sentence_model is None:
                from sentence_transformers import SentenceTransformer
                self.sentence_model = SentenceTransformer(self.sentence_model_name)
            return self.sentence_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        return normalize(self.local.transform(texts), norm="l2").toarray().astype(np.float32)
