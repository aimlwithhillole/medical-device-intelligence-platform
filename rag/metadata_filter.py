"""Structured (non-semantic) filtering over retrieved incident results, by
device type, failure mode, and/or severity. Filtering is applied post-hoc
on retrieved candidates rather than as a native FAISS pre-filter — at this
dataset scale a post-hoc filter is simpler and just as fast; for a much
larger corpus this would move to a filtered ANN index (e.g. FAISS
IDSelector or a metadata-aware store like Qdrant/Weaviate).
"""
from dataclasses import dataclass
from typing import List, Optional

from rag.vector_store import SearchResult


@dataclass
class IncidentFilters:
    device_type: Optional[str] = None
    failure_mode: Optional[str] = None
    severity: Optional[str] = None

    def is_empty(self) -> bool:
        return not any([self.device_type, self.failure_mode, self.severity])


def apply_filters(results: List[SearchResult], filters: IncidentFilters) -> List[SearchResult]:
    if filters.is_empty():
        return results

    def matches(result: SearchResult) -> bool:
        meta = result.metadata
        if filters.device_type and meta.get("device_type", "").lower() != filters.device_type.lower():
            return False
        if filters.failure_mode and meta.get("failure_mode", "").lower() != filters.failure_mode.lower():
            return False
        if filters.severity and meta.get("severity", "").lower() != filters.severity.lower():
            return False
        return True

    return [r for r in results if matches(r)]
