# Dockerfile: small, reproducible, non-root
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock      # pinned versions only
COPY app/ app/
COPY models/triage-lgbm-2026-11-01.txt models/            # or pull from the model registry at start
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

# docker build -t triage:2026-11-01 .
# docker run -p 8000:8000 triage:2026-11-01
