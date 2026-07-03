"""
tests/test_quality_checks.py

Basic unit tests for the data quality gate. Run with: pytest tests/
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from pipeline.quality_checks import _is_near_duplicate


def test_near_duplicate_detected():
    a = "The refund window is thirty days from purchase date for all items."
    b = "The refund window is thirty days from purchase date for all items!"
    assert _is_near_duplicate(b, [a]) is True


def test_distinct_documents_not_flagged():
    a = "The refund window is thirty days from purchase date."
    b = "Employees may request time off through the HR portal."
    assert _is_near_duplicate(b, [a]) is False


def test_empty_others_list():
    assert _is_near_duplicate("Some text here.", []) is False
