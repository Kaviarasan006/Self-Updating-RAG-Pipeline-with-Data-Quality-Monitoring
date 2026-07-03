"""
monitoring/drift_monitor.py

Compares the centroid of newly-ingested embeddings against a stored
baseline embedding distribution (the centroid of the corpus at the time
the baseline was last set). A large cosine distance between the new
batch's centroid and the baseline suggests either:
  - the embedding model changed, or
  - the incoming documents are topically very different from the
    existing corpus (e.g. someone dumped in an unrelated dataset)

This is a simplified analogue of embedding drift monitoring used in real
MLOps setups (e.g. comparing distribution statistics over time rather
than a full statistical test like KL divergence, which you could swap in).
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings
from monitoring.metrics_store import log_drift_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("drift_monitor")


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return float(1 - np.dot(a_norm, b_norm))


def _load_baseline() -> np.ndarray | None:
    if settings.BASELINE_EMBEDDING_PATH.exists():
        data = json.loads(settings.BASELINE_EMBEDDING_PATH.read_text())
        return np.array(data["centroid"])
    return None


def _save_baseline(centroid: np.ndarray, n_vectors: int) -> None:
    settings.BASELINE_EMBEDDING_PATH.write_text(
        json.dumps({"centroid": centroid.tolist(), "n_vectors": n_vectors})
    )


def get_all_embeddings() -> np.ndarray:
    from pipeline.chunk_embed import get_collection
    collection = get_collection()
    result = collection.get(include=["embeddings"])
    embeddings = result.get("embeddings")
    if embeddings is None or len(embeddings) == 0:
        return np.empty((0, settings.EMBEDDING_DIM))
    return np.array(embeddings)


def run() -> dict:
    all_embeddings = get_all_embeddings()
    batch_size = all_embeddings.shape[0]

    if batch_size < settings.DRIFT_MIN_BATCH_SIZE:
        logger.info("Corpus too small (%d vectors) to compute meaningful drift.", batch_size)
        return {"skipped": True, "reason": "batch_too_small", "batch_size": batch_size}

    current_centroid = all_embeddings.mean(axis=0)
    baseline = _load_baseline()

    if baseline is None:
        logger.info("No baseline found — setting current corpus as baseline.")
        _save_baseline(current_centroid, batch_size)
        log_drift_score(cosine_distance=0.0, batch_size=batch_size, alert_triggered=False)
        return {"skipped": False, "distance": 0.0, "alert": False, "baseline_set": True}

    distance = _cosine_distance(current_centroid, baseline)
    alert = distance >= settings.DRIFT_COSINE_DISTANCE_ALERT

    logger.info("Embedding drift cosine distance from baseline: %.4f (alert=%s)", distance, alert)
    log_drift_score(cosine_distance=distance, batch_size=batch_size, alert_triggered=alert)

    # Slowly update the baseline toward the new centroid (exponential moving average)
    # so the baseline tracks gradual, legitimate corpus growth rather than flagging forever.
    updated_centroid = 0.9 * baseline + 0.1 * current_centroid
    _save_baseline(updated_centroid, batch_size)

    return {"skipped": False, "distance": distance, "alert": alert, "baseline_set": False}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
    if result.get("alert"):
        logger.warning("DRIFT ALERT: embedding distribution shifted significantly from baseline.")
