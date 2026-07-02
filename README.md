# Medical Device Intelligence Platform

An AI investigation assistant for medical device incident analysis. Given a
free-text description of a new incident (optionally with structured filters
like device type or failure mode), it retrieves similar historical incidents
and produces an **explainable** root-cause hypothesis — not just "here are
similar cases," but *why* each one was surfaced and *how confident* the
hypothesis is.

This is a portfolio project built on a synthetic incident dataset. It is not
affiliated with, and contains no data from, any employer, hospital, or
regulatory body.

## Why "explainable" matters here

A bare similarity search ("these 5 reports look similar") isn't enough for
an investigation tool used in a safety-critical domain. This system pairs
**semantic vector retrieval** (FAISS + Sentence-Transformers) with
**structured metadata matching** (device type, failure mode, severity), and
for every retrieved case it reports:

- the semantic similarity score and a human-readable confidence bucket
  (High / Medium / Low match)
- which structured fields matched exactly (device type, failure mode)
- an aggregated root-cause hypothesis across the top matches, with a
  confidence score based on how consistent the failure mode is across them

## Architecture

```
Free-text incident description + optional filters (device_type, failure_mode, severity)
                              │
                              ▼
                    ┌──────────────────┐
                    │ IncidentRetriever│  Embeds the query, runs FAISS
                    │                  │  similarity search, applies
                    └────────┬─────────┘  structured metadata filtering.
                              │
                              ▼
                    ┌──────────────────┐
                    │ RootCauseExplainer│ Scores match confidence per result,
                    │                  │  aggregates a root-cause hypothesis
                    └────────┬─────────┘  across the top matches.
                              │
                              ▼
                    Investigation report: similar incidents + rationale
                    + aggregated hypothesis + confidence
```

## Project layout

```
medical-device-intelligence-platform/
├── rag/
│   ├── ingestion.py         Loads incident records from CSV
│   ├── embeddings.py        Sentence-Transformers embedding wrapper
│   ├── vector_store.py      FAISS index with metadata store, save/load
│   └── metadata_filter.py   Structured filtering by device/failure/severity
├── agents/
│   ├── incident_retriever.py    Vector search + metadata filtering
│   ├── root_cause_explainer.py  Confidence scoring + hypothesis aggregation
│   └── investigation_engine.py  Ties retrieval + explanation together
├── data/incident_reports/incidents.csv   Synthetic sample dataset (30 records)
├── scripts/ingest_incidents.py           Builds the FAISS index from the CSV
├── tests/                   Unit tests (offline, no model downloads required)
├── main.py                  FastAPI backend
├── app_streamlit.py         Streamlit investigation UI
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Build the index

```bash
python scripts/ingest_incidents.py
```

## Run the API

```bash
uvicorn main:app --reload
```

```bash
curl -X POST http://localhost:8000/investigate \
  -H "Content-Type: application/json" \
  -d '{"description": "Infusion pump stopped delivering medication mid-cycle, battery indicator showed full charge", "top_k": 5}'
```

## Run the UI

```bash
streamlit run app_streamlit.py
```

## Running tests

```bash
pytest
```

Tests use a deterministic fake embedding function, so the full suite runs
offline with no model downloads — useful for CI.

## Dataset

`data/incident_reports/incidents.csv` contains 30 synthetic medical device
incident reports across six device types (infusion pumps, insulin pumps,
ventilators, pacemakers, defibrillators, patient monitors) and seven failure
modes (battery failure, software crash, alarm malfunction, mechanical jam,
connector failure, calibration drift, overheating). It exists purely to
demonstrate the retrieval and explainability pipeline — it is not real
adverse event data.
