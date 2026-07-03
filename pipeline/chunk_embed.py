"""
pipeline/chunk_embed.py

Chunks newly-passed-quality documents, embeds them, and upserts into a
local Chroma vector store. Each chunk is tagged with ingested_at and a
source content hash so stale/replaced versions can be cleanly retired.

Swap `embed_texts()` for an OpenAI/Cohere/Anthropic embeddings call if
you don't want a local sentence-transformers model.
"""
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("chunk_embed")


def chunk_text(text: str, chunk_size: int = settings.CHUNK_SIZE, overlap: int = settings.CHUNK_OVERLAP) -> list[str]:
    """Simple sliding-window character chunker. Swap for a token-aware splitter in production."""
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def embed_texts(texts: list[str]):
    """Embed a list of strings. Returns a list of float vectors."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
    return model.encode(texts, normalize_embeddings=True).tolist()


def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(settings.VECTOR_STORE_DIR))
    return client.get_or_create_collection(name="documents")


def embed_and_upsert(relative_paths: list[str], current_hashes: dict) -> int:
    """
    Chunk + embed each file, upsert into Chroma, and return total chunks upserted.
    Existing chunks for a given source file are deleted first so re-ingesting a
    changed file doesn't leave orphaned stale chunks behind.
    """
    if not relative_paths:
        logger.info("No documents to embed.")
        return 0

    collection = get_collection()
    now = datetime.now(timezone.utc).isoformat()
    total_chunks = 0

    for rel_path in relative_paths:
        full_path = settings.RAW_DATA_DIR / rel_path
        text = full_path.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        if not chunks:
            continue

        # remove old chunks for this source before adding fresh ones
        collection.delete(where={"source": rel_path})

        embeddings = embed_texts(chunks)
        ids = [f"{rel_path}::chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source": rel_path,
                "chunk_index": i,
                "content_hash": current_hashes.get(rel_path, ""),
                "ingested_at": now,
            }
            for i in range(len(chunks))
        ]
        collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        total_chunks += len(chunks)
        logger.info("Embedded %s -> %d chunks", rel_path, len(chunks))

    logger.info("Total chunks upserted this run: %d", total_chunks)
    return total_chunks


def remove_deleted(deleted_paths: list[str]) -> None:
    if not deleted_paths:
        return
    collection = get_collection()
    for rel_path in deleted_paths:
        collection.delete(where={"source": rel_path})
        logger.info("Removed chunks for deleted source: %s", rel_path)


if __name__ == "__main__":
    from pipeline.ingest import run as ingest_run, update_manifest
    from pipeline.quality_checks import run_quality_checks
    from monitoring.metrics_store import log_pipeline_run

    changes = ingest_run()
    quality_report = run_quality_checks(changes["to_process"])

    n_chunks = embed_and_upsert(quality_report.passed, changes["current_hashes"])
    remove_deleted(changes["deleted"])

    update_manifest(quality_report.passed, changes["current_hashes"], changes["deleted"])

    log_pipeline_run(
        new_docs=len(changes["to_process"]),
        changed_docs=0,  # to_process already merges new+changed; split out if you want the distinction
        deleted_docs=len(changes["deleted"]),
        quarantined_docs=len(quality_report.quarantined),
        chunks_upserted=n_chunks,
    )
