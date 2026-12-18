FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sentinel/ sentinel/
COPY tests/ tests/
COPY run_pipeline.py .
# Override in production: docker run -e SENTINEL_LEDGER_KEY=... (from a secrets manager)
ENV SENTINEL_LEDGER_KEY=demo-only-key-change-me
CMD ["python", "run_pipeline.py"]
