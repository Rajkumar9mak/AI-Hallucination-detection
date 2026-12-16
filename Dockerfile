# CPU-Only Production Dockerfile for ClaimGuard AI
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMBEDDING_DEVICE=cpu \
    NLI_DEVICE=cpu \
    INTERNAL_SIGNAL_DEVICE=cpu \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

WORKDIR /app

# Create non-root user cleanly
RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY --chown=appuser:appuser . .

RUN mkdir -p /app/data/documents /app/data/indexes /app/data/results/exports && \
    chown -R appuser:appuser /app/data

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD python -c "from config.health import check_system_health; res = check_system_health(); assert res['database']['status'] == 'healthy'" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
