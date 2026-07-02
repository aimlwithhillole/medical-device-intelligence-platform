"""InvestigationEngine: the single entry point that ties IncidentRetriever
and RootCauseExplainer together into one investigate() call.
"""
from agents.incident_retriever import IncidentRetriever
from agents.root_cause_explainer import InvestigationReport, RootCauseExplainer
from rag.metadata_filter import IncidentFilters


class InvestigationEngine:
    def __init__(self, retriever: IncidentRetriever, explainer: RootCauseExplainer):
        self.retriever = retriever
        self.explainer = explainer

    def investigate(self, description: str, filters: IncidentFilters | None = None) -> InvestigationReport:
        filters = filters or IncidentFilters()
        results = self.retriever.run(description, filters)
        return self.explainer.explain(description, results, filters_applied=not filters.is_empty())
