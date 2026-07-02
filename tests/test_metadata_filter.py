from rag.metadata_filter import IncidentFilters, apply_filters
from rag.vector_store import SearchResult


def _result(device_type, failure_mode, severity):
    return SearchResult(
        text="desc",
        source="INC-000",
        score=0.9,
        metadata={"device_type": device_type, "failure_mode": failure_mode, "severity": severity},
    )


def test_empty_filters_returns_all():
    results = [_result("Infusion Pump", "Battery Failure", "High")]
    filtered = apply_filters(results, IncidentFilters())
    assert filtered == results


def test_filters_by_device_type():
    results = [
        _result("Infusion Pump", "Battery Failure", "High"),
        _result("Ventilator", "Software Crash", "Critical"),
    ]
    filtered = apply_filters(results, IncidentFilters(device_type="Ventilator"))
    assert len(filtered) == 1
    assert filtered[0].metadata["device_type"] == "Ventilator"


def test_filters_are_case_insensitive():
    results = [_result("Infusion Pump", "Battery Failure", "High")]
    filtered = apply_filters(results, IncidentFilters(device_type="infusion pump"))
    assert len(filtered) == 1


def test_combined_filters_are_ANDed():
    results = [
        _result("Infusion Pump", "Battery Failure", "High"),
        _result("Infusion Pump", "Software Crash", "High"),
    ]
    filtered = apply_filters(
        results, IncidentFilters(device_type="Infusion Pump", failure_mode="Battery Failure")
    )
    assert len(filtered) == 1
    assert filtered[0].metadata["failure_mode"] == "Battery Failure"
