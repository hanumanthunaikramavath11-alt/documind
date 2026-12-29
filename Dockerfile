FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1     HF_HOME=/home/documind/.cache/huggingface
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends     tesseract-ocr tesseract-ocr-eng libgomp1 ca-certificates     && rm -rf /var/lib/apt/lists/*
COPY requirements-base.txt requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0     && pip install -r requirements.txt
RUN useradd -m -u 10001 documind && mkdir -p /app/data /home/documind/.cache/huggingface     && chown -R documind:documind /app /home/documind
COPY --chown=documind:documind documind ./documind
COPY --chown=documind:documind frontend ./frontend
COPY --chown=documind:documind .streamlit ./.streamlit
USER documind
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "documind.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
