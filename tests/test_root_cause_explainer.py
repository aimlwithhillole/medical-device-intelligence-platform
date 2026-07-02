from agents.root_cause_explainer import RootCauseExplainer
from rag.vector_store import SearchResult


def _result(incident_id, device_type, failure_mode, severity, score):
    return SearchResult(
        text=f"Description for {incident_id}",
        source=incident_id,
        score=score,
        metadata={
            "incident_id": incident_id,
            "device_type": device_type,
            "failure_mode": failure_mode,
            "severity": severity,
            "date": "2025-01-01",
        },
    )


def test_confidence_labels_by_threshold():
    explainer = RootCauseExplainer(high_threshold=0.6, medium_threshold=0.35)
    assert explainer._confidence_label(0.8) == "High match"
    assert explainer._confidence_label(0.45) == "Medium match"
    assert explainer._confidence_label(0.1) == "Low match"


def test_hypothesis_aggregates_most_common_failure_mode():
    explainer = RootCauseExplainer()
    results = [
        _result("INC-001", "Infusion Pump", "Battery Failure", "High", 0.8),
        _result("INC-002", "Infusion Pump", "Battery Failure", "Medium", 0.7),
        _result("INC-003", "Infusion Pump", "Software Crash", "High", 0.5),
    ]
    report = explainer.explain("pump issue", results)

    assert report.hypothesis_failure_mode == "Battery Failure"
    assert report.hypothesis_confidence == round(2 / 3, 2)
    assert len(report.matches) == 3
    assert report.matches[0].confidence_label == "High match"


def test_no_results_produces_empty_report():
    explainer = RootCauseExplainer()
    report = explainer.explain("no matches", [])
    assert report.matches == []
    assert report.hypothesis_failure_mode is None
    assert "No sufficiently similar" in report.hypothesis_explanation
