"""Ears and mouth.

Ears:  microphone (sounddevice) + speech-to-text (faster-whisper, runs offline).
Mouth: text-to-speech (Piper, runs offline) + playback.

No audio is ever saved to disk.
"""

import queue
import re
import time

import numpy as np

SAMPLE_RATE = 16000
CHUNK = 512  # 32 ms of audio per voice-detector step (what Silero VAD expects)

# Things Whisper sometimes "hears" in silence or noise. Ignored when they are the whole answer.
HALLUCINATIONS = {
    "", "you", "thank you", "thanks", "thank you for watching", "thanks for watching",
    "bye", "okay", "ok", "so", "uh", "um", "hmm", "mm", "please subscribe",
    "subtitles by the amara.org community",
}


class Mic:
    """Reads the microphone in 32 ms pieces on a background thread."""

    def __init__(self, device=None):
        import sounddevice as sd
        self.q = queue.Queue()
        self.rem = np.zeros(0, dtype=np.int16)
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                     blocksize=CHUNK, device=device, callback=self._callback)

    def _callback(self, indata, frames, time_info, status):
        self.rem = np.concatenate([self.rem, indata[:, 0]])
        while len(self.rem) >= CHUNK:
            self.q.put((time.monotonic(), self.rem[:CHUNK].copy()))
            self.rem = self.rem[CHUNK:]

    def start(self):
        self.stream.start()

    def stop(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass

    def drain(self):
        items = []
        while True:
            try:
                items.append(self.q.get_nowait())
            except queue.Empty:
                return items


class Ears:
    """Speech to text with faster-whisper. The model downloads once (base is about 145 MB)."""

    def __init__(self, size="base", cpu_threads=4):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=cpu_threads)

    def transcribe(self, audio_int16, language):
        audio = audio_int16.astype(np.float32) / 32768.0
        segments, _info = self.model.transcribe(
            audio, language=language, beam_size=1, best_of=1, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True, vad_filter=False)
        parts = [s.text.strip() for s in segments if getattr(s, "no_speech_prob", 0.0) < 0.6]
        text = " ".join(p for p in parts if p).strip()
        if text.lower().strip(" .,!?") in HALLUCINATIONS:
            return ""
        return text


class Voice:
    """Text to speech with a Piper voice (one voice file per language pack)."""

    def __init__(self, onnx_path):
        from piper import PiperVoice
        self.voice = PiperVoice.load(str(onnx_path))

    def synth(self, text):
        pieces, rate = [], None
        for chunk in self.voice.synthesize(text):
            pieces.append(chunk.audio_float_array)
            rate = chunk.sample_rate
        if not pieces:
            return None, None
        return np.concatenate(pieces).astype(np.float32), rate


def play(audio, rate, should_stop):
    """Play audio through the speakers. Returns early if should_stop() becomes True."""
    import sounddevice as sd
    sd.play(audio, rate)
    deadline = time.monotonic() + len(audio) / rate + 2.0
    time.sleep(0.05)
    while time.monotonic() < deadline:
        try:
            active = sd.get_stream().active
        except Exception:
            active = False
        if not active:
            break
        if should_stop():
            sd.stop()
            return False
        time.sleep(0.02)
    return True


# ---------------------------------------------------------------------------
# Text helpers (pure logic, tested in tests/test_logic.py)
# ---------------------------------------------------------------------------

_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")


def clean_for_speech(text):
    """Remove things a voice should not read out: markdown symbols, emojis, think tags."""
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    text = re.sub(r"[*_#`>~|\[\]{}]", " ", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SentenceSplitter:
    """Cuts streaming AI text into sentences, so the voice can start on the first one
    while the AI is still writing the rest."""

    ENDERS = ".!?…"
    NO_SPACE_ENDERS = "。！？।॥"  # Chinese 。！？ and Hindi danda । ॥

    def __init__(self):
        self.buf = ""

    def push(self, piece):
        self.buf += piece
        out = []
        while True:
            cut = self._find_cut()
            if cut is None:
                return out
            sentence = self.buf[:cut].strip()
            self.buf = self.buf[cut:]
            if sentence:
                out.append(sentence)

    def _find_cut(self):
        b = self.buf
        for i, ch in enumerate(b):
            if ch in self.NO_SPACE_ENDERS:
                return i + 1
            if ch in self.ENDERS and i >= 2 and i + 1 < len(b) and b[i + 1].isspace():
                return i + 1
        if len(b) > 220:  # a very long sentence: cut at a comma or a space
            k = max(b.rfind(", ", 0, 220), b.rfind(" ", 0, 220))
            if k > 40:
                return k + 1
        return None

    def flush(self):
        rest = self.buf.strip()
        self.buf = ""
        return [rest] if rest else []


class ThinkFilter:
    """Drops <think>...</think> blocks if a model writes its private reasoning into the answer."""

    def __init__(self):
        self.inside = False
        self.pending = ""

    def feed(self, text):
        self.pending += text
        out = ""
        while True:
            if self.inside:
                j = self.pending.find("</think>")
                if j < 0:
                    self.pending = self.pending[-8:]
                    return out
                self.pending = self.pending[j + len("</think>"):]
                self.inside = False
            else:
                j = self.pending.find("<think>")
                if j < 0:
                    k = self.pending.rfind("<")
                    if k >= 0 and len(self.pending) - k < len("<think>"):
                        out += self.pending[:k]
                        self.pending = self.pending[k:]
                    else:
                        out += self.pending
                        self.pending = ""
                    return out
                out += self.pending[:j]
                self.pending = self.pending[j + len("<think>"):]
                self.inside = True

    def flush(self):
        rest = "" if self.inside else self.pending
        self.pending = ""
        self.inside = False
        return rest
