"""Ingestion API: accepts extracted invoices, queues them, and serves the review page."""
import uuid
from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
from typing import Annotated, Literal, Optional

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

import broker
import store
from review_page import render_review_page

Money = Annotated[Decimal, Field(ge=0, max_digits=14, decimal_places=2)]


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1, max_length=200)
    sku: Optional[str] = Field(default=None, max_length=50)
    quantity: Annotated[Decimal, Field(ge=0, max_digits=10, decimal_places=3)]
    unit_price: Money
    amount: Money


class InvoiceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    invoice_number: str = Field(min_length=1, max_length=50)
    vendor_id: str = Field(min_length=1, max_length=50)
    po_number: str = Field(min_length=1, max_length=50)
    currency: str = Field(min_length=3, max_length=3)
    invoice_date: date
    subtotal: Money
    tax: Money
    shipping: Money
    total: Money
    line_items: list[LineItem] = Field(min_length=1, max_length=200)
    extraction_confidence: float = Field(ge=0, le=1,
                                         description="Lowest confidence among extracted fields")


@asynccontextmanager
async def lifespan(_):
    store.init()
    yield


app = FastAPI(title="Invoice ingestion API", lifespan=lifespan)
celery_app = broker.make_celery()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/invoices", status_code=202)
@app.post("/webhooks/invoice", status_code=202)  # same handler, for webhook senders
def submit_invoice(invoice: InvoiceIn):
    job_id = uuid.uuid4().hex
    payload = invoice.model_dump(mode="json")
    store.create_job(job_id, payload)
    try:
        celery_app.send_task(broker.TASK_NAME, args=[job_id, payload])
    except Exception:
        store.finish_job(job_id, "QUEUE_ERROR", {"reasons": ["could not publish to the broker"]})
        raise HTTPException(status_code=503, detail="Queue unavailable; the invoice was not queued")
    return {"job_id": job_id, "status": "QUEUED"}


@app.get("/invoices/{job_id}")
def get_invoice(job_id: str):
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    return job


@app.get("/review", response_class=HTMLResponse)
def review_page():
    return render_review_page(store.list_jobs("NEEDS_REVIEW"))


@app.post("/review/{job_id}")
def submit_review(job_id: str,
                  decision: Annotated[Literal["approve", "reject"], Form()],
                  reviewer: Annotated[str, Form(min_length=1, max_length=50)]):
    if not store.review(job_id, decision, reviewer.strip()):
        raise HTTPException(status_code=409, detail="Job not found or already reviewed")
    return RedirectResponse("/review", status_code=303)
