import os
import re

from embedding.embedder import Embedder
from search.store import ChunkStore


class RAG:
    def __init__(self, store: ChunkStore):
        self.store = store
        self.embedder = Embedder()

    def answer(self, query: str, limit: int = 5, source: str | None = None) -> dict:
        vector = self.embedder.encode([query])[0]
        matches = self.store.search(vector, limit=limit, source=source)
        matches = [item for item in matches if item["score"] > 0]
        if not matches:
            return {"answer": "I couldn't find relevant information in the synced documents.", "sources": [], "contexts": []}

        if os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            context = "\n\n".join(f"[{i + 1}] {item['file_name']}\n{item['text']}" for i, item in enumerate(matches))
            response = OpenAI().chat.completions.create(
                model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                temperature=0,
                messages=[
                    {"role": "system", "content": "Answer using only the supplied document excerpts. If they do not answer the question, say so. Cite supporting filenames in your answer."},
                    {"role": "user", "content": f"Question: {query}\n\nDocument excerpts:\n{context}"},
                ],
            )
            answer = response.choices[0].message.content or "I couldn't find relevant information in the synced documents."
        else:
            # Rank individual sentences so a relevant chunk does not promote its unrelated lines.
            sentences = []
            for item in matches:
                for sentence in re.split(r"(?<=[.!?])\s+|\n+", item["text"]):
                    if sentence.strip():
                        sentences.append((sentence.strip(), item["file_name"]))
            sentence_vectors = self.embedder.encode([sentence for sentence, _ in sentences])
            ranked = sorted(
                ((float(vector @ sentence_vector), sentence, name)
                 for (sentence, name), sentence_vector in zip(sentences, sentence_vectors)),
                reverse=True,
            )
            selected = [(text, name) for score, text, name in ranked if score > 0][:3]
            answer = " ".join(f"{text} [{name}]" for text, name in selected)
        return {"answer": answer, "sources": list(dict.fromkeys(item["file_name"] for item in matches)),
                "contexts": [{"file_name": item["file_name"], "score": round(item["score"], 4), "text": item["text"]} for item in matches]}
