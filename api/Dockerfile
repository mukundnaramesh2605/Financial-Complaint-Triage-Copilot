FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/tmp/huggingface
WORKDIR /app

# The CPU build of torch avoids several GB of GPU libraries.
RUN pip install --no-cache-dir torch==2.16.0 \
    --index-url https://download.pytorch.org/whl/cpu
COPY requirements/api.txt requirements/api.txt
RUN pip install --no-cache-dir -r requirements/api.txt

# The app user must own the code, or private file modes block it.
RUN useradd --create-home appuser
COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser api/ api/
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
