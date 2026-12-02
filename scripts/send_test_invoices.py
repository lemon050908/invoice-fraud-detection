"""Send four test invoices to the running API and show how each one is routed."""
import copy
import json
import time
import urllib.error
import urllib.request
from datetime import date, timedelta

API = "http://127.0.0.1:8000"
RUN = int(time.time()) % 1000000


def call(path, body=None):
    request = urllib.request.Request(API + path, method="POST" if body else "GET",
                                     data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"API error {error.code}: {error.read().decode()}")
    except urllib.error.URLError as error:
        raise SystemExit(f"Cannot reach {API}: {error.reason}. Is docker compose running?")


GOOD = {
    "invoice_number": f"INV-{RUN}", "vendor_id": "V-100", "po_number": "PO-5001",
    "currency": "INR", "invoice_date": date.today().isoformat(),
    "subtotal": "21000.00", "tax": "0.00", "shipping": "0.00", "total": "21000.00",
    "extraction_confidence": 0.97,
    "line_items": [
        {"description": "Office Chair", "quantity": "4", "unit_price": "2500.00", "amount": "10000.00"},
        {"description": "Desk Lamp", "quantity": "10", "unit_price": "600.00", "amount": "6000.00"},
        {"description": "Printer Paper", "quantity": "20", "unit_price": "250.00", "amount": "5000.00"}]}

LOW = copy.deepcopy(GOOD)
LOW.update(invoice_number=f"INV-{RUN + 1}", extraction_confidence=0.62,
           invoice_date=(date.today() - timedelta(days=1)).isoformat())

WRONG_PRICE = copy.deepcopy(GOOD)
WRONG_PRICE.update(invoice_number=f"INV-{RUN + 2}", subtotal="23000.00", total="23000.00",
                   invoice_date=(date.today() - timedelta(days=2)).isoformat())
WRONG_PRICE["line_items"][0].update(unit_price="3000.00", amount="12000.00")

CASES = [("1. High confidence, matches PO", GOOD, "AUTO_PROCESSED"),
         ("2. Low extraction confidence", LOW, "NEEDS_REVIEW"),
         ("3. Price differs from PO", WRONG_PRICE, "NEEDS_REVIEW"),
         ("4. Invoice 1 sent again (duplicate)", GOOD, "NEEDS_REVIEW")]

if __name__ == "__main__":
    ok = 0
    for name, invoice, expected in CASES:
        job = call("/invoices", invoice)
        print(f"{name}\n   queued as {job['job_id']} ({job['status']})")
        for _ in range(120):
            state = call(f"/invoices/{job['job_id']}")
            if state["status"] not in ("QUEUED", "PROCESSING"):
                break
            time.sleep(0.5)
        reasons = (state["result"] or {}).get("reasons", [])
        good = state["status"] == expected
        ok += good
        print(f"   {'PASS' if good else 'FAIL'}: {state['status']} (expected {expected})")
        for reason in reasons[:3]:
            print(f"      - {reason}")
    print(f"\n{ok}/{len(CASES)} routed as expected. Review page: {API}/review")
    raise SystemExit(0 if ok == len(CASES) else 1)
