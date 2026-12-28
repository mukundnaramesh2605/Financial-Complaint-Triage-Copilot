FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements/ui.txt requirements/ui.txt
RUN pip install --no-cache-dir -r requirements/ui.txt

# The app user must own the code, or private file modes block it.
RUN useradd --create-home appuser
COPY --chown=appuser:appuser .streamlit/ .streamlit/
COPY --chown=appuser:appuser ui/ ui/
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health', timeout=4)"]
CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
