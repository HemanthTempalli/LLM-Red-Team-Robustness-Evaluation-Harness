# ==========================================
# Robustness Range — Production Dockerfile
# Multi-stage build for minimal image size
# ==========================================

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# ---- Dependencies ----
FROM base AS deps

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Application ----
FROM deps AS app

# Copy application code (not venv, not .env)
COPY core/ core/
COPY eval/ eval/
COPY tests/ tests/
COPY data/.gitkeep data/.gitkeep
COPY app_streamlit.py .
COPY app_gradio.py .
COPY README.md .

# Create data directory for SQLite cache
RUN mkdir -p data

# Expose Streamlit default port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default: run Streamlit
CMD ["streamlit", "run", "app_streamlit.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
