FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY worker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd -u 1000 -m app && mkdir /data && chown app /data
COPY shared/store.py shared/broker.py ./
COPY worker/celery_worker.py worker/pipeline.py ./
COPY matching/matching_engine.py matching/mock_erp.json fraud_detection/fraud_detection.py ./
USER app
CMD ["celery", "-A", "celery_worker", "worker", "--loglevel=info", "--concurrency=2"]
