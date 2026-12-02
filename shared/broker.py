"""Celery/RabbitMQ settings shared by the API (publisher) and the worker (consumer)."""
import os
from urllib.parse import quote

from celery import Celery

TASK_NAME = "invoice.process"


def broker_url():
    user = quote(os.environ.get("RABBITMQ_USER", "invoice"), safe="")
    password = quote(os.environ["RABBITMQ_PASSWORD"], safe="")
    host = os.environ.get("RABBITMQ_HOST", "rabbitmq")
    return f"amqp://{user}:{password}@{host}:5672//"


def make_celery():
    app = Celery("invoice", broker=broker_url())
    app.conf.update(
        task_serializer="json", accept_content=["json"],
        task_ignore_result=True,          # results are kept in our own database
        task_default_queue="invoices",
        task_acks_late=True,              # a task lost with a crashed worker is redelivered
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
    )
    return app
