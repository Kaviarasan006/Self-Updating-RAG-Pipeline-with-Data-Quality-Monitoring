"""Central configuration for the self-updating RAG pipeline."""
import os
from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
QUARANTINE_DIR = PROCESSED_DIR / "quarantine"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
METRICS_DB_PATH = PROJECT_ROOT / "data" / "metrics.db"
EVAL_SET_PATH = PROJECT_ROOT / "evals" / "eval_set.jsonl"
BASELINE_EMBEDDING_PATH = PROCESSED_DIR / "baseline_embedding_stats.json"

# --- Embedding / LLM config ---
# Swap these for OpenAI/Cohere/Anthropic clients in production.
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
EMBEDDING_DIM = 384  # matches all-MiniLM-L6-v2; update if you swap models
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "claude-sonnet-4-6")

# --- Chunking ---
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# --- Retrieval ---
TOP_K = 5

# --- Data quality thresholds ---
MIN_CHARS_PER_DOC = 30          # docs shorter than this are quarantined
MAX_DUPLICATE_SIMILARITY = 0.98  # near-duplicate content threshold
STALE_DOC_DAYS = 180             # docs older than this are flagged "stale"

# --- Drift monitoring thresholds ---
DRIFT_COSINE_DISTANCE_ALERT = 0.15  # centroid shift that triggers an alert
DRIFT_MIN_BATCH_SIZE = 5            # don't compute drift on tiny batches

# --- Retrieval eval thresholds ---
PRECISION_AT_K_ALERT_THRESHOLD = 0.6
RECALL_AT_K_ALERT_THRESHOLD = 0.6

for d in (RAW_DATA_DIR, PROCESSED_DIR, QUARANTINE_DIR, VECTOR_STORE_DIR):
    d.mkdir(parents=True, exist_ok=True)
