# ==============================================================================
# Loan Policy RAG Assistant - Container Specification
# Architecture: Containerized Application Layer connecting to Host/External Ollama
#
# NOTE: Docker Desktop is not installed on this local development environment.
# This Dockerfile and docker-compose.yml are provided and reviewed, but have not
# been build-verified in this pass.
#
# To build and run in a Docker-enabled environment:
#   docker build -t loan-policy-rag .
#   docker run -d -p 8000:8000 -p 8501:8501 \
#     -e OLLAMA_BASE_URL="http://host.docker.internal:11434" \
#     -e LLM_MODEL="llama3:latest" \
#     --add-host host.docker.internal:host-gateway \
#     --name loan-policy-rag-svc loan-policy-rag
# ==============================================================================

FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered terminal logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL="http://host.docker.internal:11434" \
    LLM_MODEL="llama3:latest" \
    PORT=8000

WORKDIR /app

# Install minimal system utilities (curl for container healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and regulatory knowledge assets
COPY api.py /app/api.py
COPY app.py /app/app.py
COPY src/ /app/src/
COPY data/ /app/data/
COPY models/ /app/models/
COPY supabase/ /app/supabase/

# Expose FastAPI REST service (8000) and Streamlit dashboard (8501)
EXPOSE 8000
EXPOSE 8501

# Health check calling the native FastAPI /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default execution: run the production FastAPI REST API via Uvicorn
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
