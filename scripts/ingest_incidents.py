"""Builds a FAISS index from the incident reports CSV.

Usage:
    python scripts/ingest_incidents.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from rag.embeddings import get_embedding_model
from rag.ingestion import load_incidents
from rag.vector_store import FaissVectorStore


def main():
    print(f"Loading incidents from: {settings.incidents_csv}")
    records = load_incidents(settings.incidents_csv)
    print(f"Loaded {len(records)} incident record(s)")

    print(f"Loading embedding model: {settings.embedding_model_name}")
    embedding_model = get_embedding_model(settings.embedding_model_name)

    texts = [r.embedding_text() for r in records]
    print("Embedding incident records...")
    vectors = embedding_model.encode(texts)

    store = FaissVectorStore(dim=vectors.shape[1])
    store.add(
        vectors=vectors,
        texts=[r.description for r in records],
        sources=[r.incident_id for r in records],
        metadatas=[r.to_metadata() for r in records],
    )

    store.save(settings.index_dir)
    print(f"Saved index with {len(records)} vectors to: {settings.index_dir}")


if __name__ == "__main__":
    main()
