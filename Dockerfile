FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Run as a non-root user (required by Hugging Face Spaces, good practice everywhere)
RUN useradd -m -u 1000 appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/_stcore/health' % os.environ['PORT'])"
# $PORT is injected by Render/Railway/Cloud Run; Hugging Face Spaces uses the 7860 default.
CMD streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0
