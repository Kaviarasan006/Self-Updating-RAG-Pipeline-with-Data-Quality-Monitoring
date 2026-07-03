"""
pipeline/quality_checks.py

Data quality gate that runs BEFORE new/changed documents are embedded and
upserted into the vector store. Anything that fails a check is quarantined
(copied to data/processed/quarantine/) with a reason, instead of silently
polluting the index.

Checks implemented:
  - empty / too-short documents
  - encoding errors (unreadable as UTF-8)
  - near-duplicate content (vs. other docs in the current batch)
  - missing required structure (non-empty after whitespace strip)
"""
import logging
import shutil
import sys
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("quality_checks")


@dataclass
class QualityReport:
    passed: list[str] = field(default_factory=list)
    quarantined: dict[str, str] = field(default_factory=dict)  # path -> reason

    def summary(self) -> dict:
        return {
            "passed_count": len(self.passed),
            "quarantined_count": len(self.quarantined),
            "quarantined": self.quarantined,
        }


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _is_near_duplicate(text: str, others: list[str]) -> bool:
    for other in others:
        ratio = SequenceMatcher(None, text, other).quick_ratio()
        if ratio >= settings.MAX_DUPLICATE_SIMILARITY:
            return True
    return False


def run_quality_checks(relative_paths: list[str]) -> QualityReport:
    report = QualityReport()
    seen_texts: list[str] = []

    for rel_path in relative_paths:
        full_path = settings.RAW_DATA_DIR / rel_path
        text = _read_text(full_path)

        if text is None:
            report.quarantined[rel_path] = "encoding_error"
            _quarantine(full_path, rel_path, "encoding_error")
            continue

        stripped = text.strip()
        if len(stripped) < settings.MIN_CHARS_PER_DOC:
            report.quarantined[rel_path] = "too_short_or_empty"
            _quarantine(full_path, rel_path, "too_short_or_empty")
            continue

        if _is_near_duplicate(stripped, seen_texts):
            report.quarantined[rel_path] = "near_duplicate"
            _quarantine(full_path, rel_path, "near_duplicate")
            continue

        seen_texts.append(stripped)
        report.passed.append(rel_path)

    logger.info(
        "Quality checks: %d passed, %d quarantined",
        len(report.passed), len(report.quarantined),
    )
    return report


def _quarantine(full_path: Path, rel_path: str, reason: str) -> None:
    dest = settings.QUARANTINE_DIR / f"{reason}__{rel_path.replace('/', '__')}"
    try:
        shutil.copy(full_path, dest)
    except FileNotFoundError:
        pass
    logger.warning("Quarantined %s (reason: %s)", rel_path, reason)


if __name__ == "__main__":
    import json
    from pipeline.ingest import run as ingest_run

    changes = ingest_run()
    report = run_quality_checks(changes["to_process"])
    print(json.dumps(report.summary(), indent=2))
