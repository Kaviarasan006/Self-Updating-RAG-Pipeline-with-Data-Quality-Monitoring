"""
monitoring/retrieval_eval.py

Runs a fixed eval set of (question -> expected source document) pairs
against the live vector index and logs precision@k / recall@k, plus an
optional LLM-judged faithfulness score for the generated answer. This is
what catches retrieval quality regressions automatically instead of
relying on users to notice the assistant got worse.

Faithfulness scoring calls the Anthropic API if ANTHROPIC_API_KEY is set;
otherwise it's skipped and only retrieval metrics are logged.
"""
import json
import logging
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings
from monitoring.metrics_store import log_retrieval_eval

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("retrieval_eval")


def load_eval_set() -> list[dict]:
    if not settings.EVAL_SET_PATH.exists():
        return []
    with open(settings.EVAL_SET_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieve(question: str, k: int = settings.TOP_K) -> list[dict]:
    from pipeline.chunk_embed import embed_texts, get_collection
    collection = get_collection()
    query_embedding = embed_texts([question])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=k)

    hits = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        hits.append({"text": doc, "source": meta.get("source"), "distance": dist})
    return hits


def score_faithfulness(question: str, retrieved_texts: list[str]) -> float | None:
    """Optional: ask an LLM to judge whether retrieved chunks plausibly answer the question."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key or not retrieved_texts:
        return None

    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    context = "\n---\n".join(retrieved_texts)
    prompt = (
        f"Question: {question}\n\nRetrieved context:\n{context}\n\n"
        "On a scale of 0.0 to 1.0, how well does the retrieved context contain "
        "information that would let someone answer the question accurately? "
        "Respond with ONLY a number between 0.0 and 1.0."
    )
    try:
        response = client.messages.create(
            model=settings.LLM_MODEL_NAME,
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text.strip()
        return float(text)
    except Exception as e:
        logger.warning("Faithfulness scoring failed: %s", e)
        return None


def run() -> dict:
    eval_set = load_eval_set()
    if not eval_set:
        logger.info("No eval set found at %s — skipping retrieval eval.", settings.EVAL_SET_PATH)
        return {"skipped": True}

    hits_at_k, total_relevant_found, faithfulness_scores = 0, 0, []

    for item in eval_set:
        question = item["question"]
        expected_source = item["expected_source"]
        results = retrieve(question)

        retrieved_sources = [r["source"] for r in results]
        found = expected_source in retrieved_sources
        if found:
            hits_at_k += 1
            total_relevant_found += 1

        score = score_faithfulness(question, [r["text"] for r in results])
        if score is not None:
            faithfulness_scores.append(score)

    n = len(eval_set)
    precision_at_k = hits_at_k / n if n else 0.0
    recall_at_k = total_relevant_found / n if n else 0.0  # 1 relevant doc per question in this eval set
    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else None

    alert = precision_at_k < settings.PRECISION_AT_K_ALERT_THRESHOLD or recall_at_k < settings.RECALL_AT_K_ALERT_THRESHOLD

    logger.info(
        "Retrieval eval: precision@k=%.2f recall@k=%.2f faithfulness=%s alert=%s",
        precision_at_k, recall_at_k, avg_faithfulness, alert,
    )

    log_retrieval_eval(
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        faithfulness_score=avg_faithfulness,
        num_questions=n,
        alert_triggered=alert,
    )

    return {
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "faithfulness": avg_faithfulness,
        "alert": alert,
        "num_questions": n,
    }


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
