"""Routing logic: confidence check + 3-way matching + fraud checks -> auto or review."""
import os
import random
from datetime import date, timedelta
from pathlib import Path

import fraud_detection
import matching_engine
import store

_HERE = Path(__file__).resolve().parent
# In the Docker image the file sits next to this one; in the repository it is in matching/
ERP_PATH = next(p for p in (_HERE / "mock_erp.json", _HERE.parent / "matching" / "mock_erp.json")
                if p.exists())
ERP = matching_engine.load_erp(ERP_PATH)
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.90"))


def fraud_record(payload):
    return {"vendor_id": payload["vendor_id"], "invoice_number": payload["invoice_number"],
            "date": date.fromisoformat(payload["invoice_date"]),
            "total": float(payload["total"]),
            "line_amounts": [float(i["amount"]) for i in payload["line_items"]]}


def decide(payload, history, erp=ERP, threshold=CONFIDENCE_THRESHOLD):
    """Return the routing decision. Anything doubtful goes to a person."""
    reasons, queues = [], []
    confidence = payload.get("extraction_confidence")
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1 or confidence < threshold):
        reasons.append(f"low extraction confidence ({confidence}; minimum {threshold})")
        queues.append("LOW_CONFIDENCE")

    match = matching_engine.three_way_match(payload, erp)
    if match["route"] != "AUTO_APPROVAL":
        reasons += [f"matching: {e}" for e in match["exceptions"]]
        queues.append("MATCH_EXCEPTION")

    fraud = fraud_detection.assess(fraud_record(payload), history)
    if fraud["decision"] != "NO_FLAGS":
        reasons += [f"fraud check: {r}" for r in fraud["reasons"]]
        queues.append("FRAUD_REVIEW")

    return {"status": "NEEDS_REVIEW" if reasons else "AUTO_PROCESSED",
            "queues": queues, "reasons": reasons, "confidence": confidence,
            "matching": match, "fraud": fraud,
            "note": "AUTO_PROCESSED means the checks passed; it does not release payment."}


def process_job(job_id, payload):
    store.set_status(job_id, "PROCESSING")
    try:
        result = decide(payload, store.history_for(payload["vendor_id"], exclude_job=job_id))
    except Exception as error:  # fail closed: an error never auto-approves
        result = {"status": "NEEDS_REVIEW", "queues": ["PROCESSING_ERROR"],
                  "reasons": [f"processing error: {error!r}"]}
    store.finish_job(job_id, result["status"], result)
    try:  # remember every submission so that re-sent invoices are caught as duplicates
        store.add_history(job_id, fraud_record(payload))
    except Exception:
        pass
    return result


def make_seed_history(vendor="V-100", count=120, seed=1):
    """Demo history for vendor V-100 so that the behaviour checks have data."""
    rng, day, records = random.Random(seed), date.today() - timedelta(days=7), []
    for i in range(count):
        total = round(rng.gauss(20000, 1500), 2)
        records.append({"vendor_id": vendor, "invoice_number": f"OLD-{2000 + count - i}",
                        "date": day, "total": total, "line_amounts": [total]})
        day -= timedelta(days=rng.randint(5, 9))
    return records[::-1]
