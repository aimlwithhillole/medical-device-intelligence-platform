"""Wraps a Sentence-Transformers model behind a small, swappable interface.

The model is loaded lazily on first use so importing this module (e.g. in
tests) never triggers a network call or a slow model load.
"""
from typing import List, Protocol

import numpy as np


class EmbeddingModel(Protocol):
    def encode(self, texts: List[str]) -> np.ndarray:
        ...


class SentenceTransformerEmbedding:
    """Default embedding backend, backed by sentence-transformers."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None  # lazy-loaded

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: List[str]) -> np.ndarray:
        model = self._load()
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # so inner product == cosine similarity
            show_progress_bar=False,
        )
        return embeddings.astype("float32")


def get_embedding_model(model_name: str) -> EmbeddingModel:
    return SentenceTransformerEmbedding(model_name)
