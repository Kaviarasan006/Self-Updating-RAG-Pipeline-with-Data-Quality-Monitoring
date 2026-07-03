"""
pipeline/ingest.py

Detects new, changed, and deleted documents in data/raw/ by comparing
content hashes against a manifest. Only new/changed files are returned
for downstream chunking + embedding, so we never reprocess the full
corpus on every scheduled run.
"""
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest")

SUPPORTED_EXTENSIONS = {".txt", ".md"}  # extend with .pdf/.docx via your file-reading tooling


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_manifest() -> dict:
    if settings.MANIFEST_PATH.exists():
        return json.loads(settings.MANIFEST_PATH.read_text())
    return {}


def _save_manifest(manifest: dict) -> None:
    settings.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


def scan_raw_dir() -> dict:
    """Return {relative_path: hash} for every supported file currently on disk."""
    current = {}
    for path in settings.RAW_DATA_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            rel = str(path.relative_to(settings.RAW_DATA_DIR))
            current[rel] = _file_hash(path)
    return current


def detect_changes() -> dict:
    """
    Compare current files against the manifest.
    Returns dict with keys: new, changed, deleted, unchanged (lists of relative paths).
    """
    manifest = _load_manifest()
    current = scan_raw_dir()

    new, changed, unchanged = [], [], []
    for rel_path, file_hash in current.items():
        if rel_path not in manifest:
            new.append(rel_path)
        elif manifest[rel_path]["hash"] != file_hash:
            changed.append(rel_path)
        else:
            unchanged.append(rel_path)

    deleted = [p for p in manifest if p not in current]

    return {
        "new": new,
        "changed": changed,
        "deleted": deleted,
        "unchanged": unchanged,
        "_current_hashes": current,
    }


def update_manifest(processed_paths: list[str], current_hashes: dict, deleted: list[str]) -> None:
    """Mark given paths as ingested in the manifest; remove deleted ones."""
    manifest = _load_manifest()
    now = datetime.now(timezone.utc).isoformat()

    for rel_path in processed_paths:
        manifest[rel_path] = {
            "hash": current_hashes[rel_path],
            "last_ingested_at": now,
        }

    for rel_path in deleted:
        manifest.pop(rel_path, None)

    _save_manifest(manifest)


def run() -> dict:
    changes = detect_changes()
    logger.info(
        "Scan complete: %d new, %d changed, %d deleted, %d unchanged",
        len(changes["new"]), len(changes["changed"]),
        len(changes["deleted"]), len(changes["unchanged"]),
    )
    to_process = changes["new"] + changes["changed"]
    if not to_process:
        logger.info("Nothing new to ingest.")
    return {
        "to_process": to_process,
        "deleted": changes["deleted"],
        "current_hashes": changes["_current_hashes"],
    }


if __name__ == "__main__":
    result = run()
    print(json.dumps({"to_process": result["to_process"], "deleted": result["deleted"]}, indent=2))
