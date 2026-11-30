# Web version for a cloud server (Azure Container Apps, any Docker host).
# Contains Ollama + the AI model + Whisper + the English and Hindi voices, so it starts without downloads.
#   docker build -t ellipsis .
#   docker run -p 8000:8000 ellipsis        then open http://localhost:8000
FROM ollama/ollama:latest

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH

WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY . .

ARG MODEL=qwen3.5:2b-q4_K_M
ENV ELLIPSIS_MODEL=${MODEL} OLLAMA_KEEP_ALIVE=24h HOST=0.0.0.0 PORT=8000 APP_NAME=Ellipsis
RUN (ollama serve > /tmp/ollama.log 2>&1 &) && sleep 8 && ollama pull ${MODEL}
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"
RUN python -c "import packs; [packs.download_pack(l) for l in packs.load_languages() if l['id'] in ('en', 'hi')]"

EXPOSE 8000
ENTRYPOINT []
CMD ["sh", "-c", "ollama serve & exec python server.py"]
