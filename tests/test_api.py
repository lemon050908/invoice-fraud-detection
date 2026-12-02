"""API tests. They need fastapi, httpx and python-multipart (pip install -r requirements-dev.txt);
the broker is replaced by a stub, so Celery and RabbitMQ are not needed."""
import copy
import importlib
import sys
import types
from datetime import date

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
try:
    import python_multipart  # noqa: F401
except ImportError:
    pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

import store  # noqa: E402

PAYLOAD = {
    "invoice_number": "INV-1", "vendor_id": "V-100", "po_number": "PO-5001", "currency": "INR",
    "invoice_date": date.today().isoformat(), "subtotal": "21000.00", "tax": "0.00",
    "shipping": "0.00", "total": "21000.00", "extraction_confidence": 0.97,
    "line_items": [{"description": "Office Chair", "quantity": "4",
                    "unit_price": "2500.00", "amount": "10000.00"}]}


class FakeCelery:
    def __init__(self):
        self.sent, self.fail = [], False

    def send_task(self, name, args):
        if self.fail:
            raise ConnectionError("broker down")
        self.sent.append((name, args))


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake = FakeCelery()
    broker = types.ModuleType("broker")
    broker.TASK_NAME = "invoice.process"
    broker.make_celery = lambda: fake
    monkeypatch.setitem(sys.modules, "broker", broker)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "api.db"))
    main = importlib.import_module("main")
    with TestClient(main.app) as test_client:
        test_client.fake = fake
        yield test_client
    sys.modules.pop("main", None)


def test_valid_invoice_is_queued(client):
    response = client.post("/invoices", json=PAYLOAD)
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert client.fake.sent[0][1][0] == job_id
    assert client.get(f"/invoices/{job_id}").json()["status"] == "QUEUED"


def test_webhook_endpoint_behaves_the_same(client):
    assert client.post("/webhooks/invoice", json=PAYLOAD).status_code == 202


@pytest.mark.parametrize("change", [
    {"extraction_confidence": 2}, {"total": "-1.00"}, {"line_items": []},
    {"unexpected": "field"}, {"currency": "RUPEES"}])
def test_invalid_payloads_are_rejected(client, change):
    assert client.post("/invoices", json=copy.deepcopy(PAYLOAD) | change).status_code == 422
    assert client.fake.sent == []


def test_unknown_job_returns_404(client):
    assert client.get("/invoices/nope").status_code == 404


def test_broker_failure_returns_503_and_marks_the_job(client):
    client.fake.fail = True
    assert client.post("/invoices", json=PAYLOAD).status_code == 503


def test_review_flow(client):
    store.create_job("r1", {**PAYLOAD, "invoice_number": "INV-REVIEW"})
    store.finish_job("r1", "NEEDS_REVIEW", {"reasons": ["why"], "queues": [], "confidence": 0.5})
    assert "INV-REVIEW" in client.get("/review").text
    done = client.post("/review/r1", data={"decision": "approve", "reviewer": "Asha"},
                       follow_redirects=False)
    assert done.status_code == 303
    again = client.post("/review/r1", data={"decision": "reject", "reviewer": "Bob"})
    assert again.status_code == 409
    assert client.post("/review/r1", data={"decision": "maybe", "reviewer": "A"}).status_code == 422
