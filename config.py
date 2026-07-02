"""Central configuration loaded from environment variables (with defaults)."""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    index_dir: str = os.getenv("INDEX_DIR", "data/index")
    incidents_csv: str = os.getenv("INCIDENTS_CSV", "data/incident_reports/incidents.csv")
    top_k: int = int(os.getenv("TOP_K", "5"))

    # Confidence bucket thresholds on cosine similarity score (0-1 range,
    # since embeddings are normalized and FAISS uses inner product).
    high_confidence_threshold: float = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", "0.6"))
    medium_confidence_threshold: float = float(os.getenv("MEDIUM_CONFIDENCE_THRESHOLD", "0.35"))


settings = Settings()
