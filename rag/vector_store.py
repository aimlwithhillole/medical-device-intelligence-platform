"""A thin FAISS wrapper that also persists chunk text + metadata alongside
the vectors, since FAISS itself only stores vectors and integer IDs.
"""
import json
import os
import pickle
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class SearchResult:
    text: str
    source: str
    score: float
    metadata: dict


class FaissVectorStore:
    def __init__(self, dim: int):
        import faiss  # imported here so importing this module doesn't require faiss at collection time

        self.dim = dim
        self._faiss = faiss
        self.index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors = cosine similarity
        self.records: List[dict] = []  # parallel array: records[i] describes vector i

    def add(self, vectors: np.ndarray, texts: List[str], sources: List[str], metadatas: List[dict]):
        if len(vectors) == 0:
            return
        assert vectors.shape[1] == self.dim, f"Expected dim {self.dim}, got {vectors.shape[1]}"
        self.index.add(vectors)
        for text, source, metadata in zip(texts, sources, metadatas):
            self.records.append({"text": text, "source": source, "metadata": metadata})

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        if self.index.ntotal == 0:
            return []
        query_vector = query_vector.reshape(1, -1)
        scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            record = self.records[idx]
            results.append(
                SearchResult(
                    text=record["text"],
                    source=record["source"],
                    score=float(score),
                    metadata=record["metadata"],
                )
            )
        return results

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        self._faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "records.pkl"), "wb") as f:
            pickle.dump(self.records, f)
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump({"dim": self.dim, "count": len(self.records)}, f)

    @classmethod
    def load(cls, directory: str) -> "FaissVectorStore":
        import faiss

        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)

        store = cls(dim=meta["dim"])
        store.index = faiss.read_index(os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "records.pkl"), "rb") as f:
            store.records = pickle.load(f)
        return store

    @classmethod
    def exists(cls, directory: str) -> bool:
        return os.path.exists(os.path.join(directory, "index.faiss")) and os.path.exists(
            os.path.join(directory, "records.pkl")
        )
