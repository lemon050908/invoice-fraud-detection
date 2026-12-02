"""Routing: confidence + matching + fraud -> auto-processed or review (temporary database)."""
import copy
from datetime import date

import pytest

import pipeline
import store

GOOD = {
    "invoice_number": "INV-9001", "vendor_id": "V-100", "po_number": "PO-5001",
    "currency": "INR", "invoice_date": date.today().isoformat(),
    "subtotal": "21000.00", "tax": "0.00", "shipping": "0.00", "total": "21000.00",
    "extraction_confidence": 0.97,
    "line_items": [
        {"description": "Office Chair", "quantity": "4", "unit_price": "2500.00", "amount": "10000.00"},
        {"description": "Desk Lamp", "quantity": "10", "unit_price": "600.00", "amount": "6000.00"},
        {"description": "Printer Paper", "quantity": "20", "unit_price": "250.00", "amount": "5000.00"}],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "test.db"))
    store.init()
    store.seed_history_if_empty(pipeline.make_seed_history())


def run(job_id, payload):
    store.create_job(job_id, payload)
    return pipeline.process_job(job_id, payload)


def test_high_confidence_matching_invoice_is_auto_processed(db):
    result = run("a", GOOD)
    assert result["status"] == "AUTO_PROCESSED" and result["reasons"] == []
    assert store.get_job("a")["status"] == "AUTO_PROCESSED"


def test_low_confidence_goes_to_review(db):
    payload = copy.deepcopy(GOOD) | {"invoice_number": "INV-9002", "extraction_confidence": 0.62}
    result = run("b", payload)
    assert result["status"] == "NEEDS_REVIEW" and result["queues"] == ["LOW_CONFIDENCE"]


@pytest.mark.parametrize("bad", [None, "high", True, 1.5, -0.1])
def test_missing_or_invalid_confidence_goes_to_review(db, bad):
    payload = copy.deepcopy(GOOD) | {"extraction_confidence": bad}
    assert run("c", payload)["status"] == "NEEDS_REVIEW"


def test_price_mismatch_goes_to_review(db):
    payload = copy.deepcopy(GOOD) | {"invoice_number": "INV-9003",
                                     "subtotal": "23000.00", "total": "23000.00"}
    payload["line_items"][0].update(unit_price="3000.00", amount="12000.00")
    result = run("d", payload)
    assert "MATCH_EXCEPTION" in result["queues"]


def test_resubmitted_invoice_is_flagged_as_duplicate(db):
    assert run("e1", GOOD)["status"] == "AUTO_PROCESSED"
    second = run("e2", GOOD)
    assert second["status"] == "NEEDS_REVIEW" and "FRAUD_REVIEW" in second["queues"]


def test_redelivery_of_the_same_job_does_not_flag_itself(db):
    store.create_job("f", GOOD)
    assert pipeline.process_job("f", GOOD)["status"] == "AUTO_PROCESSED"
    assert pipeline.process_job("f", GOOD)["status"] == "AUTO_PROCESSED"


def test_processing_errors_fail_closed(db):
    payload = copy.deepcopy(GOOD) | {"invoice_date": "not-a-date"}
    result = run("g", payload)
    assert result["status"] == "NEEDS_REVIEW" and result["queues"] == ["PROCESSING_ERROR"]
