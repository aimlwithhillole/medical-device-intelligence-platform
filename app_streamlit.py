"""Streamlit UI for the Medical Device Intelligence Platform."""
import streamlit as st

from agents.incident_retriever import IncidentRetriever
from agents.investigation_engine import InvestigationEngine
from agents.root_cause_explainer import RootCauseExplainer
from config import settings
from rag.embeddings import get_embedding_model
from rag.metadata_filter import IncidentFilters
from rag.vector_store import FaissVectorStore

st.set_page_config(page_title="Medical Device Intelligence Platform", page_icon="🩺")
st.title("🩺 Medical Device Intelligence Platform")
st.caption("AI-assisted incident investigation with explainable root-cause hypotheses.")


@st.cache_resource
def load_engine():
    if not FaissVectorStore.exists(settings.index_dir):
        return None
    vector_store = FaissVectorStore.load(settings.index_dir)
    embedding_model = get_embedding_model(settings.embedding_model_name)
    retriever = IncidentRetriever(vector_store, embedding_model, top_k=settings.top_k)
    explainer = RootCauseExplainer()
    return InvestigationEngine(retriever, explainer)


engine = load_engine()

if engine is None:
    st.warning(
        "No index found yet. Run `python scripts/ingest_incidents.py` "
        "from the project root, then reload this page."
    )
else:
    description = st.text_area(
        "Incident description",
        placeholder="e.g. Infusion pump stopped delivering medication mid-cycle, "
        "battery indicator showed full charge...",
        height=100,
    )

    col1, col2, col3 = st.columns(3)
    device_type = col1.selectbox(
        "Device type filter",
        ["Any", "Infusion Pump", "Insulin Pump", "Ventilator", "Pacemaker", "Defibrillator", "Patient Monitor"],
    )
    failure_mode = col2.selectbox(
        "Failure mode filter",
        [
            "Any", "Battery Failure", "Software Crash", "Alarm Malfunction",
            "Mechanical Jam", "Connector Failure", "Calibration Drift", "Overheating",
        ],
    )
    severity = col3.selectbox("Severity filter", ["Any", "Low", "Medium", "High", "Critical"])

    if st.button("Investigate", type="primary") and description.strip():
        filters = IncidentFilters(
            device_type=None if device_type == "Any" else device_type,
            failure_mode=None if failure_mode == "Any" else failure_mode,
            severity=None if severity == "Any" else severity,
        )

        report = engine.investigate(description, filters)

        st.subheader("Root-cause hypothesis")
        if report.hypothesis_failure_mode:
            st.metric("Most likely failure mode", report.hypothesis_failure_mode,
                       f"{report.hypothesis_confidence:.0%} confidence")
        st.write(report.hypothesis_explanation)

        st.subheader(f"Similar incidents ({len(report.matches)})")
        for match in report.matches:
            with st.expander(f"{match.incident_id} — {match.device_type} — {match.confidence_label}"):
                st.write(f"**Failure mode:** {match.failure_mode}")
                st.write(f"**Severity:** {match.severity}")
                st.write(f"**Date:** {match.date}")
                st.write(f"**Description:** {match.description}")
                st.caption(f"Rationale: {match.rationale}")
