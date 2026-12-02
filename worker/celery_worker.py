"""Celery worker: consumes invoice jobs from RabbitMQ and runs the heavy checks."""
from celery.signals import worker_init

import broker
import pipeline
import store

app = broker.make_celery()


@worker_init.connect
def prepare(**_):
    store.init()
    store.seed_history_if_empty(pipeline.make_seed_history())


@app.task(name=broker.TASK_NAME)
def process_invoice(job_id, payload):
    print(f"[worker] picked up job {job_id} (invoice {payload.get('invoice_number')})", flush=True)
    result = pipeline.process_job(job_id, payload)
    print(f"[worker] job {job_id} -> {result['status']} {result.get('queues', [])}", flush=True)
