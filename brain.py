"""Brain: the AI conversation partner.

Talks to Ollama (https://ollama.com), which runs the language model on this
computer. Nothing is sent to the internet. Default model: Qwen3.5 2B (4-bit),
about 1.9 GB, supports 201 languages, fits on an 8 GB RAM laptop.

Uses only the Python standard library to talk to Ollama, so there is nothing
extra to install.
"""

import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("ELLIPSIS_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

# Ignore any system proxy: Ollama runs on this computer.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaError(Exception):
    pass


def _open(path, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if data is None else "POST")
    return _OPENER.open(req, timeout=timeout)


def list_models():
    with _open("/api/tags", timeout=5) as r:
        data = json.load(r)
    return [m.get("name") or m.get("model") for m in data.get("models", [])]


def is_running():
    try:
        list_models()
        return True
    except Exception:
        return False


def has_model(name):
    names = list_models()
    return name in names or (name + ":latest") in names


# Models that work well for short spoken conversations on a laptop, best first.
# The first one already installed is used, so nothing new has to be downloaded.
PREFERRED = ["gemma4:e2b-it-qat", "qwen3.5:2b-q4_K_M", "gemma4:e2b", "qwen3.5:2b",
             "gemma4:e4b-it-qat", "nemotron-3-nano:4b", "qwen3.5:0.8b"]
DEFAULT_MODEL = "qwen3.5:2b-q4_K_M"  # downloaded (1.9 GB) only if none of the above is installed


def pick_installed_model():
    try:
        names = set(list_models())
    except Exception:
        return DEFAULT_MODEL
    for name in PREFERRED:
        if name in names or name + ":latest" in names:
            return name
    return DEFAULT_MODEL


def pull(name, on_progress=None):
    """Download a model through Ollama (same as `ollama pull <name>`)."""
    with _open("/api/pull", {"model": name, "stream": True}, timeout=3600) as r:
        for line in r:
            if not line.strip():
                continue
            d = json.loads(line)
            if "error" in d:
                raise OllamaError(d["error"])
            if on_progress:
                on_progress(d.get("status", ""), d.get("completed"), d.get("total"))


def load(name, keep_alive="30m"):
    """Load the model into memory now, so the first answer is not slow."""
    with _open("/api/chat", {"model": name, "messages": [], "keep_alive": keep_alive}, timeout=600) as r:
        r.read()


def chat_stream(name, messages, options=None, should_stop=None, keep_alive="30m"):
    """Yield the AI's answer piece by piece as it is written."""
    payload = {"model": name, "messages": messages, "stream": True, "think": False,
               "keep_alive": keep_alive, "options": options or {}}
    try:
        resp = _open("/api/chat", payload, timeout=600)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        if "think" in body.lower():
            # This model has no thinking switch: ask again without it.
            payload.pop("think", None)
            resp = _open("/api/chat", payload, timeout=600)
        else:
            raise OllamaError(f"Ollama said: {body.strip()}") from exc
    with resp:
        for line in resp:
            if should_stop and should_stop():
                return
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "error" in d:
                raise OllamaError(d["error"])
            piece = (d.get("message") or {}).get("content") or ""
            if piece:
                yield piece
            if d.get("done"):
                return
