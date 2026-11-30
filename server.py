"""
Web version, for the live demo.

The judge's browser does the camera, face tracking, voice detection and
turn-taking (web/index.html), so video never leaves their computer. This server
does the three heavy parts: speech to text (Whisper), the AI (Ollama) and the
voice (Piper). It keeps no audio, no text and no history: the browser sends the
conversation so far with each turn.

Run:   python server.py            then open http://localhost:8000
Name:  set APP_NAME=Ellipsis          (optional, changes the name shown on the page)
"""

import base64
import io
import json
import os
import threading
import time
import wave
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import brain
import packs
from prompts import GREETING_REQUEST, LEVELS, OPTIONS, system_prompt
from speech import ThinkFilter, clean_for_speech

HERE = Path(__file__).resolve().parent
APP_NAME = os.environ.get("APP_NAME", "Ellipsis")
ASR_SIZE = os.environ.get("ELLIPSIS_ASR", "base")
LANGS = packs.load_languages()
STATE = {"model": os.environ.get("ELLIPSIS_MODEL"), "ready": False, "note": "starting"}

app = FastAPI(title=APP_NAME)
_lock = threading.Lock()
_ears = None
_voices = {}


def get_lang(lang_id):
    for lang in LANGS:
        if lang["id"] == lang_id:
            return lang
    raise HTTPException(400, f"unknown language {lang_id}")


def ears():
    global _ears
    with _lock:
        if _ears is None:
            from speech import Ears
            _ears = Ears(ASR_SIZE)
    return _ears


def voice_for(lang):
    with _lock:
        if lang["id"] not in _voices:
            from speech import Voice
            path = packs.installed_voice(lang) or packs.download_pack(lang)
            _voices[lang["id"]] = Voice(path)
        return _voices[lang["id"]]


def model():
    if not STATE["model"]:
        STATE["model"] = brain.pick_installed_model()
    return STATE["model"]


def warm_up():
    """Load everything once at start, so the first judge does not wait."""
    try:
        STATE["note"] = "waiting for Ollama"
        for _ in range(120):
            if brain.is_running():
                break
            time.sleep(1)
        name = model()
        if not brain.has_model(name):
            STATE["note"] = f"downloading {name}"
            brain.pull(name)
        STATE["note"] = "loading the AI model"
        brain.load(name, keep_alive="24h")
        STATE["note"] = "loading speech recognition"
        ears()
        STATE["note"] = "loading the English voice"
        voice_for(get_lang("en"))
        STATE["ready"], STATE["note"] = True, "ready"
        print(f"Ready. Model: {name}")
    except Exception as exc:  # keep serving; the page shows the problem
        STATE["note"] = f"problem: {exc}"
        print("Warm-up problem:", exc)


threading.Thread(target=warm_up, daemon=True).start()


def to_wav_b64(audio, rate):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ask_ai(lang, level, history, content):
    messages = [{"role": "system", "content": system_prompt(APP_NAME, lang["name"], level)}]
    messages += [m for m in history[-12:] if m.get("role") in ("user", "assistant")]
    messages.append({"role": "user", "content": content})
    tf = ThinkFilter()
    text = "".join(tf.feed(p) for p in brain.chat_stream(model(), messages, OPTIONS, keep_alive="24h"))
    return clean_for_speech(text + tf.flush())


def speak(lang, text):
    audio, rate = voice_for(lang).synth(text)
    return to_wav_b64(audio, rate) if audio is not None else None


def check_level(level):
    if level not in LEVELS:
        raise HTTPException(400, "unknown level")


@app.get("/")
def index():
    return FileResponse(HERE / "web" / "index.html")


@app.get("/api/config")
def config():
    return {"name": APP_NAME, "model": STATE["model"], "ready": STATE["ready"], "note": STATE["note"],
            "languages": [{"id": l["id"], "name": l["name"], "ready": packs.installed_voice(l) is not None}
                          for l in LANGS]}


@app.post("/api/pack")
def pack(lang: str = Form(...)):
    voice_for(get_lang(lang))
    return {"ok": True}


@app.post("/api/greet")
def greet(lang: str = Form(...), level: str = Form("beginner"), topic: str = Form("your day")):
    check_level(level)
    language = get_lang(lang)
    reply = ask_ai(language, level, [], GREETING_REQUEST.format(language=language["name"], topic=topic[:60]))
    return {"reply": reply, "audio": speak(language, reply) if reply else None}


@app.post("/api/turn")
def turn(audio: UploadFile = File(...), lang: str = Form(...), level: str = Form("beginner"),
         history: str = Form("[]")):
    check_level(level)
    language = get_lang(lang)
    raw = audio.file.read()
    with wave.open(io.BytesIO(raw), "rb") as w:
        if w.getframerate() != 16000 or w.getsampwidth() != 2:
            raise HTTPException(400, "send 16 kHz 16-bit mono WAV")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    started = time.monotonic()
    heard = ears().transcribe(pcm, language["whisper"])
    asr_s = time.monotonic() - started
    if not heard:
        return {"heard": "", "reply": None, "audio": None}
    try:
        past = json.loads(history)
    except Exception:
        past = []
    reply = ask_ai(language, level, past if isinstance(past, list) else [], heard)
    return {"heard": heard, "reply": reply, "audio": speak(language, reply) if reply else None,
            "timing": {"asr_s": round(asr_s, 2), "total_s": round(time.monotonic() - started, 2)}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
