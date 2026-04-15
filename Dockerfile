# UrbanNest Analytics — Streamlit app container
# Compatible with both local Docker and Hugging Face Docker Spaces.

FROM python:3.11-slim

# ---- System setup ----------------------------------------------------------
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces runs the container as a non-root user with UID 1000.
# Creating that user up-front keeps local and HF behaviour identical.
RUN useradd -m -u 1000 appuser

WORKDIR /app

# ---- Python dependencies ---------------------------------------------------
# Copy requirements first so Docker can cache the pip-install layer.
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ---- Application code ------------------------------------------------------
COPY . .

# Make the non-root user the owner of the working directory
RUN chown -R appuser:appuser /app
USER appuser

# ---- Networking ------------------------------------------------------------
EXPOSE 8501

# Streamlit health-check (optional but nice for `docker ps`)
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# ---- Run -------------------------------------------------------------------
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
