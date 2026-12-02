# Invoice Matching and Fraud Detection

A prototype that reads supplier invoices, checks them against purchase orders (POs) and goods
receipts, screens them for duplicates and anomalies, and sends doubtful invoices to a person.

> **Status: prototype.** It is tested on synthetic (made-up) data only. Auto-processing here does
> **not** release any payment, and the services have no login. See [Limitations](#limitations).

## How it works

```
 invoice PDF/image
        |
        v
 [1 ingestion]  OpenCV (grayscale, adaptive threshold, deskew) + Tesseract
        |         -> raw text and word boxes [x_min, y_min, x_max, y_max]
        v
 [2 extraction] LayoutLM (fine-tuned token classification) -> invoice number, vendor tax ID, total
        |         rule-based table parser -> line items as JSON
        v
 POST /invoices  --->  [api: FastAPI]  --->  RabbitMQ queue  --->  [worker: Celery]
                             |                                          |
                             |                    confidence check + 3-way matching + fraud checks
                             v                                          |
                      SQLite (shared volume) <--------------------------+
                             |
              AUTO_PROCESSED          or          NEEDS_REVIEW  ->  /review page (approve / reject)
```

| Folder | Purpose |
|---|---|
| `ingestion/` | Step 2: load PDFs/images, preprocess, OCR, JSON output, inbox folder watcher |
| `extraction/` | Step 3: LayoutLM key-value extraction and line-item table parser |
| `matching/` | Step 4: deterministic 3-way matching engine and mock ERP data (`mock_erp.json`) |
| `fraud_detection/` | Step 5: duplicate, Benford's Law, Isolation Forest and amount checks |
| `api/` | Step 6: FastAPI service, review page, Dockerfile |
| `worker/` | Step 6: Celery worker and routing logic, Dockerfile |
| `shared/` | SQLite store and Celery/RabbitMQ settings used by `api` and `worker` |
| `scripts/` | `send_test_invoices.py` sends four test invoices to the running API |
| `tests/` | pytest unit and integration tests |

## Quick start (Docker)

Requires Docker Desktop.

```bash
docker compose up --build
```

In a second terminal (any Python 3.9+):

```bash
python scripts/send_test_invoices.py
```

You should see `4/4 routed as expected`. Then open http://127.0.0.1:8000/review to approve or
reject the flagged invoices. API docs are at http://127.0.0.1:8000/docs and the RabbitMQ
management page at http://127.0.0.1:15672 (user `invoice`, default password `change-me-please`).
Set `RABBITMQ_USER` and `RABBITMQ_PASSWORD` in a `.env` file to change them.

Watch the asynchronous processing with `docker compose logs -f ml_worker`.
Reset all saved data with `docker compose down -v`.

## Local development

Python 3.12 or newer is recommended. Tesseract OCR must be installed separately
(Windows: `winget install -e --id UB-Mannheim.TesseractOCR`; the scripts look in
`C:\Program Files\Tesseract-OCR`).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. On Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

### OCR pipeline

```bash
python ingestion/make_sample_invoice.py                       # creates samples/ (tilted test invoice)
python ingestion/ingestion_pipeline.py --input samples/sample_invoice.pdf
python ingestion/ingestion_pipeline.py --watch ap_inbox       # simulated AP inbox; copy files into it
```

Output goes to `output/`: a JSON file with the raw text and every word's bounding box, and a
`_boxes.png` image showing the boxes on the straightened page.

### Model training and extraction

The base `microsoft/layoutlm-base-uncased` model has an untrained classification layer, so the
script first fine-tunes it on **synthetic invoices** (240 by default, 3 epochs, lower layers
frozen so it can run on a CPU), then tests it on freshly rendered and OCR-read invoices.

```bash
python extraction/layout_parser.py                 # trains on the first run, then evaluates
python extraction/layout_parser.py --retrain --train-size 400 --epochs 4
```

The first run downloads the model and then trains. This can take a long time on a CPU. The
trained model is saved in `extraction/model/` (not committed). Results are written to
`extraction/output/`.

### Fraud checks and matching

```bash
python fraud_detection/fraud_detection.py          # scenario tests on synthetic history
```

## API

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /invoices` | Submit an extracted invoice. Returns `202` with a `job_id` |
| `POST /webhooks/invoice` | Same handler, for webhook senders (no authentication yet) |
| `GET /invoices/{job_id}` | Job status and result |
| `GET /review` | HTML page listing invoices that need review |
| `POST /review/{job_id}` | Form post: `decision` (`approve` or `reject`) and `reviewer` |

Job statuses: `QUEUED`, `PROCESSING`, `AUTO_PROCESSED`, `NEEDS_REVIEW`,
`APPROVED_BY_REVIEWER`, `REJECTED_BY_REVIEWER`, `QUEUE_ERROR`.

An invoice is sent to review when **any** of these is true: extraction confidence is below `0.90`
(`CONFIDENCE_THRESHOLD`), the 3-way match finds an exception, a fraud check flags it or cannot
run, or processing raises an error. See `scripts/send_test_invoices.py` for a complete request.

## Matching rules (`matching/matching_engine.py`)

- Lines are matched to PO lines by SKU when present, otherwise by Levenshtein similarity
  (at least 0.85) with the same numbers in both descriptions. Ambiguous matches go to review.
- Money tolerance: the larger of 0.05 or 0.5 percent, **capped at 25.00**. Quantities have no
  tolerance. Billed quantities, including earlier bills, may not exceed received or ordered ones.
- Outcomes: `Approved`, `Minor Variance Approved` or `Exception Flagged`.

## Fraud checks (`fraud_detection/fraud_detection.py`)

Duplicate detection (invoice number, plus similarity with the same amount and a matching date or
number), Benford's Law chi-square (only when there are 100+ amounts over a 100x range),
Isolation Forest on vendor behaviour, and a robust z-score on the amount. The 0-100 risk score
is a **review priority, not a fraud probability**, and a flag means "a person should check".

## Tests

```bash
python -m pytest
```

Covers matching, fraud checks, routing, the database, the review page, extraction helpers and an
OCR integration test (skipped if Tesseract is missing). API tests run when `fastapi`, `httpx` and
`python-multipart` are installed (`requirements-dev.txt`).

## Limitations

- All tests use synthetic data. Results on real invoices are unknown, and the accuracy figures
  in the original proposal (for example over 98 percent) are **not** demonstrated here.
- The API accepts already-extracted fields and a confidence value. LayoutLM extraction is not yet
  connected to the API, and the confidence in the test invoices is set by hand.
- No authentication on the API or review page; ports are bound to `127.0.0.1`. Do not expose them.
- The demo uses a mock ERP file and generated vendor history, and SQLite instead of a database server.
- Currency conversion, tax rules, multi-page invoices and duplicate payment controls are not covered.
- Check the license of the LayoutLM model weights before any commercial use.
