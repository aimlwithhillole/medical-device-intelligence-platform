"""Loads medical device incident reports from a CSV file into structured
IncidentRecord objects, combining structured fields (device type, failure
mode, severity) with a free-text description for embedding.
"""
import csv
from dataclasses import dataclass


@dataclass
class IncidentRecord:
    incident_id: str
    device_type: str
    manufacturer: str
    failure_mode: str
    severity: str
    date: str
    description: str

    def embedding_text(self) -> str:
        """Text representation used for embedding: combines structured
        fields with the free-text description so semantic search benefits
        from both the categorical context and the narrative detail.
        """
        return (
            f"Device: {self.device_type}. Failure mode: {self.failure_mode}. "
            f"Severity: {self.severity}. Description: {self.description}"
        )

    def to_metadata(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "device_type": self.device_type,
            "manufacturer": self.manufacturer,
            "failure_mode": self.failure_mode,
            "severity": self.severity,
            "date": self.date,
        }


REQUIRED_COLUMNS = {
    "incident_id",
    "device_type",
    "manufacturer",
    "failure_mode",
    "severity",
    "date",
    "description",
}


def load_incidents(csv_path: str) -> list[IncidentRecord]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Incident CSV is missing required columns: {sorted(missing)}")

        records = []
        for row in reader:
            records.append(
                IncidentRecord(
                    incident_id=row["incident_id"],
                    device_type=row["device_type"],
                    manufacturer=row["manufacturer"],
                    failure_mode=row["failure_mode"],
                    severity=row["severity"],
                    date=row["date"],
                    description=row["description"],
                )
            )
        return records
