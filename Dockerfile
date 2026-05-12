# ─────────────────────────────────────────────────────────────
# Aria Knowledge RAG — Dockerfile
#
# Docling requires torch + ML models, so this image is ~4-5GB.
# Single-stage build (multi-stage breaks torch shared libraries).
# ─────────────────────────────────────────────────────────────
FROM python:3.13-slim

WORKDIR /app

# Install system deps needed by Docling (layout analysis, PDF rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (torch + docling are large — ~3GB)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create directories that need to exist at runtime
RUN mkdir -p chroma_db uploads

# The API listens on 8000
EXPOSE 8000

# Health check — polls /health every 30s
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Launch server via run.py
CMD ["python", "run.py"]
