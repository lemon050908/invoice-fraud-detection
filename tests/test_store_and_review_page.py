"""Database rules and the review page."""
import pytest

import store
from review_page import render_review_page


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "test.db"))
    store.init()


def waiting_job(job_id, number="INV-1"):
    payload = {"invoice_number": number, "vendor_id": "V-1", "po_number": "PO-1",
               "currency": "INR", "total": "10.00"}
    store.create_job(job_id, payload)
    store.finish_job(job_id, "NEEDS_REVIEW", {"reasons": ["why"], "queues": ["LOW_CONFIDENCE"],
                                              "confidence": 0.5})


def test_a_job_can_be_reviewed_only_once(db):
    waiting_job("j1")
    assert store.review("j1", "approve", "Asha") is True
    assert store.review("j1", "reject", "Bob") is False
    assert store.get_job("j1")["status"] == "APPROVED_BY_REVIEWER"


def test_only_jobs_waiting_for_review_can_be_reviewed(db):
    store.create_job("j2", {"invoice_number": "X"})
    assert store.review("j2", "approve", "Asha") is False
    assert store.review("missing", "approve", "Asha") is False


def test_review_page_lists_waiting_jobs_and_escapes_html(db):
    waiting_job("j3", number="<script>alert(1)</script>")
    page = render_review_page(store.list_jobs("NEEDS_REVIEW"))
    assert "<script>alert" not in page and "&lt;script&gt;" in page


def test_review_page_when_empty():
    assert "No invoices are waiting" in render_review_page([])
