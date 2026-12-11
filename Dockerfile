FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 BINSNAP_DB=/tmp/binsnap.db
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY binsnap ./binsnap
COPY eval/results ./eval/results
EXPOSE 8000
# hosting platforms (Deployxa, Render, ...) pass the port to listen on in $PORT
CMD ["sh", "-c", "uvicorn binsnap.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
