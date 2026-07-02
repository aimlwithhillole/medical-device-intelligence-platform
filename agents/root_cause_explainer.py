"""RootCauseExplainer: turns a list of retrieved similar incidents into an
explainable investigation report — per-result rationale plus an aggregated
root-cause hypothesis with a confidence score.
"""
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

from config import settings
from rag.vector_store import SearchResult


@dataclass
class ExplainedMatch:
    incident_id: str
    device_type: str
    failure_mode: str
    severity: str
    date: str
    description: str
    similarity_score: float
    confidence_label: str
    rationale: str


@dataclass
class InvestigationReport:
    query: str
    matches: List[ExplainedMatch] = field(default_factory=list)
    hypothesis_failure_mode: Optional[str] = None
    hypothesis_confidence: float = 0.0
    hypothesis_explanation: str = ""


class RootCauseExplainer:
    def __init__(
        self,
        high_threshold: float = settings.high_confidence_threshold,
        medium_threshold: float = settings.medium_confidence_threshold,
    ):
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def _confidence_label(self, score: float) -> str:
        if score >= self.high_threshold:
            return "High match"
        if score >= self.medium_threshold:
            return "Medium match"
        return "Low match"

    def _rationale(self, result: SearchResult, query_filters_used: bool) -> str:
        meta = result.metadata
        parts = [f"semantic similarity {result.score:.2f}"]
        if query_filters_used:
            parts.append("matched requested filters")
        parts.append(f"device type: {meta.get('device_type')}")
        parts.append(f"failure mode: {meta.get('failure_mode')}")
        return "; ".join(parts)

    def explain(
        self, query: str, results: List[SearchResult], filters_applied: bool = False
    ) -> InvestigationReport:
        matches = [
            ExplainedMatch(
                incident_id=r.metadata.get("incident_id", "unknown"),
                device_type=r.metadata.get("device_type", "unknown"),
                failure_mode=r.metadata.get("failure_mode", "unknown"),
                severity=r.metadata.get("severity", "unknown"),
                date=r.metadata.get("date", "unknown"),
                description=r.text,
                similarity_score=r.score,
                confidence_label=self._confidence_label(r.score),
                rationale=self._rationale(r, filters_applied),
            )
            for r in results
        ]

        if not matches:
            return InvestigationReport(
                query=query,
                matches=[],
                hypothesis_failure_mode=None,
                hypothesis_confidence=0.0,
                hypothesis_explanation=(
                    "No sufficiently similar historical incidents were found to form a hypothesis."
                ),
            )

        # Aggregate root-cause hypothesis: the most common failure mode
        # among the retrieved matches, weighted by how many of the top
        # matches share it.
        failure_mode_counts = Counter(m.failure_mode for m in matches)
        top_failure_mode, count = failure_mode_counts.most_common(1)[0]
        confidence = count / len(matches)

        explanation = (
            f"{count} of {len(matches)} similar historical incidents share the failure mode "
            f"'{top_failure_mode}', suggesting this as the most likely root cause "
            f"({confidence:.0%} agreement among retrieved matches)."
        )

        return InvestigationReport(
            query=query,
            matches=matches,
            hypothesis_failure_mode=top_failure_mode,
            hypothesis_confidence=round(confidence, 2),
            hypothesis_explanation=explanation,
        )
