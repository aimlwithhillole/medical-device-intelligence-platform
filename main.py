"""FastAPI backend exposing the investigation engine over HTTP."""
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agents.incident_retriever import IncidentRetriever
from agents.investigation_engine import InvestigationEngine
from agents.root_cause_explainer import RootCauseExplainer
from config import settings
from rag.embeddings import get_embedding_model
from rag.metadata_filter import IncidentFilters
from rag.vector_store import FaissVectorStore

app = FastAPI(title="Medical Device Intelligence Platform", version="1.0.0")

_state = {"engine": None}


def _build_engine() -> InvestigationEngine:
    if not FaissVectorStore.exists(settings.index_dir):
        raise RuntimeError(
            f"No index found at '{settings.index_dir}'. Run `python scripts/ingest_incidents.py` first."
        )

    vector_store = FaissVectorStore.load(settings.index_dir)
    embedding_model = get_embedding_model(settings.embedding_model_name)

    retriever = IncidentRetriever(vector_store, embedding_model, top_k=settings.top_k)
    explainer = RootCauseExplainer()
    return InvestigationEngine(retriever, explainer)


def get_engine() -> InvestigationEngine:
    if _state["engine"] is None:
        _state["engine"] = _build_engine()
    return _state["engine"]


class InvestigateRequest(BaseModel):
    description: str
    device_type: Optional[str] = None
    failure_mode: Optional[str] = None
    severity: Optional[str] = None
    top_k: Optional[int] = None


class ExplainedMatchResponse(BaseModel):
    incident_id: str
    device_type: str
    failure_mode: str
    severity: str
    date: str
    description: str
    similarity_score: float
    confidence_label: str
    rationale: str


class InvestigateResponse(BaseModel):
    query: str
    matches: list[ExplainedMatchResponse]
    hypothesis_failure_mode: Optional[str]
    hypothesis_confidence: float
    hypothesis_explanation: str


@app.get("/health")
def health():
    return {"status": "ok", "index_ready": FaissVectorStore.exists(settings.index_dir)}


@app.post("/investigate", response_model=InvestigateResponse)
def investigate(request: InvestigateRequest):
    try:
        engine = get_engine()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    if request.top_k:
        engine.retriever.top_k = request.top_k

    filters = IncidentFilters(
        device_type=request.device_type,
        failure_mode=request.failure_mode,
        severity=request.severity,
    )

    report = engine.investigate(request.description, filters)

    return InvestigateResponse(
        query=report.query,
        matches=[ExplainedMatchResponse(**vars(m)) for m in report.matches],
        hypothesis_failure_mode=report.hypothesis_failure_mode,
        hypothesis_confidence=report.hypothesis_confidence,
        hypothesis_explanation=report.hypothesis_explanation,
    )
