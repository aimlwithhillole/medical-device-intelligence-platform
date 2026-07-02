from rag.ingestion import load_incidents


def test_loads_all_incidents():
    records = load_incidents("data/incident_reports/incidents.csv")
    assert len(records) == 30


def test_incident_fields_parsed_correctly():
    records = load_incidents("data/incident_reports/incidents.csv")
    first = records[0]
    assert first.incident_id == "INC-001"
    assert first.device_type == "Infusion Pump"
    assert first.failure_mode == "Battery Failure"
    assert first.severity == "High"


def test_embedding_text_combines_structured_and_free_text():
    records = load_incidents("data/incident_reports/incidents.csv")
    first = records[0]
    text = first.embedding_text()
    assert "Infusion Pump" in text
    assert "Battery Failure" in text
    assert first.description in text


def test_to_metadata_contains_expected_keys():
    records = load_incidents("data/incident_reports/incidents.csv")
    meta = records[0].to_metadata()
    assert set(meta.keys()) == {
        "incident_id", "device_type", "manufacturer", "failure_mode", "severity", "date",
    }
