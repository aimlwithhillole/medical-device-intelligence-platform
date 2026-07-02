"""Shared test fixtures. FakeEmbeddingModel avoids any model download so the
whole test suite runs offline and fast.
"""
import hashlib

import numpy as np
import pytest


class FakeEmbeddingModel:
    """Deterministic hash-based 'embedding' - not semantically meaningful,
    but stable and dependency-free, which is all unit tests need.
    """

    def __init__(self, dim: int = 16):
        self.dim = dim

    def encode(self, texts):
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = np.frombuffer(digest[: self.dim * 4], dtype=np.uint8).astype("float32")
            raw = raw[: self.dim] if len(raw) >= self.dim else np.pad(raw, (0, self.dim - len(raw)))
            norm = np.linalg.norm(raw)
            vectors.append(raw / norm if norm > 0 else raw)
        return np.vstack(vectors).astype("float32")


@pytest.fixture
def fake_embedding_model():
    return FakeEmbeddingModel(dim=16)
