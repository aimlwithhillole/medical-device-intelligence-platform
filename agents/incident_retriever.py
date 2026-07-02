"""IncidentRetriever: embeds the query description, runs FAISS similarity
search over historical incidents, then applies structured metadata
filtering (device type / failure mode / severity) on the candidates.
"""
from typing import List

from rag.embeddings import EmbeddingModel
from rag.metadata_filter import IncidentFilters, apply_filters
from rag.vector_store import FaissVectorStore, SearchResult


class IncidentRetriever:
    def __init__(self, vector_store: FaissVectorStore, embedding_model: EmbeddingModel, top_k: int = 5):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = top_k

    def run(self, query_text: str, filters: IncidentFilters | None = None) -> List[SearchResult]:
        filters = filters or IncidentFilters()

        # Over-fetch candidates so that post-hoc metadata filtering still
        # leaves us with up to top_k results even if some are filtered out.
        over_fetch_k = self.top_k * 4 if not filters.is_empty() else self.top_k

        query_vector = self.embedding_model.encode([query_text])[0]
        candidates = self.vector_store.search(query_vector, top_k=over_fetch_k)

        filtered = apply_filters(candidates, filters)
        return filtered[: self.top_k]
