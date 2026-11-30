"""Runs the WHOLE app for about 13 seconds with fake parts (no camera, microphone,
speakers, Whisper, Piper or Ollama needed) and checks that a conversation happens:

  calibration -> greeting -> learner speaks, looks away to think, speaks again
  -> Ellipsis waits (no cut-off), then answers -> quit

    python tests/smoke_test.py
"""

import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
T0 = time.monotonic()


def now():
    return time.monotonic() - T0


# Learner's speech plan (seconds since start). Calibration ends ~3.1 s, greeting done ~4.5 s.
SPEECH = [(5.0, 6.0), (8.2, 8.8)]          # talks, pauses 2.2 s while looking away, talks again
LOOK_AWAY = (6.1, 8.1)


def talking(t):
    return any(a <= t < b for a, b in SPEECH)


# ---------------- fake sounddevice (speakers)
sd = types.ModuleType("sounddevice")
_play_end = [0.0]


class _Stream:
    @property
    def active(self):
        return time.monotonic() < _play_end[0]


sd.play = lambda audio, rate: _play_end.__setitem__(0, time.monotonic() + len(audio) / rate)
sd.stop = lambda: _play_end.__setitem__(0, 0.0)
sd.get_stream = lambda: _Stream()
sd.query_devices = lambda: "fake"
sys.modules["sounddevice"] = sd

# ---------------- fake voice activity detector: chunk value 1000 = speech
vad_mod = types.ModuleType("pysilero_vad")


class FakeVAD:
    def __call__(self, raw):
        return 0.95 if np.frombuffer(raw, dtype=np.int16)[0] == 1000 else 0.01

    def reset(self):
        pass


vad_mod.SileroVoiceActivityDetector = FakeVAD
sys.modules["pysilero_vad"] = vad_mod

import cv2  # noqa: E402

import ellipsis  # noqa: E402
import brain  # noqa: E402
import face  # noqa: E402
import packs  # noqa: E402
import speech  # noqa: E402


class FakeMic:
    def __init__(self, device=None):
        self.t = None

    def start(self):
        self.t = time.monotonic()

    def stop(self):
        pass

    def drain(self):
        out = []
        while self.t + 0.032 <= time.monotonic():
            self.t += 0.032
            value = 1000 if talking(self.t - T0) else 0
            out.append((self.t, np.full(512, value, dtype=np.int16)))
        return out


HEARD = []


class FakeEars:
    def __init__(self, size="base"):
        pass

    def transcribe(self, audio, language):
        HEARD.append(len(audio) / 16000)
        return "I went to college and then I played cricket"


class FakeVoice:
    def __init__(self, path):
        pass

    def synth(self, text):
        return np.zeros(int(0.25 * 16000), dtype=np.float32), 16000


def fake_chat(model, messages, options=None, should_stop=None, keep_alive="30m"):
    for piece in ["Nice", " to meet you.", " Take your time.", " What did you do today?"]:
        time.sleep(0.05)
        yield piece


class FakeReader:
    def __init__(self, path):
        pass

    def read(self, frame, t):
        away = LOOK_AWAY[0] <= now() < LOOK_AWAY[1]
        return {"mouth": 0.01, "motion": 0.001, "gx": 0.45 if away else 0.0, "gy": -0.2, "turn": 0.05}

    def close(self):
        pass


class FakeCap:
    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.03)
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self):
        pass


SHOWN = []
speech.Mic, speech.Ears, speech.Voice = FakeMic, FakeEars, FakeVoice
face.FaceReader = FakeReader
face.open_camera = lambda *a, **k: FakeCap()
ellipsis.face_model_path = lambda: Path("fake.task")
brain.is_running = lambda: True
brain.has_model = lambda name: True
brain.load = lambda name, keep_alive="30m": None
brain.chat_stream = fake_chat
packs.installed_voice = lambda lang: Path("fake.onnx")
cv2.imshow = lambda name, img: SHOWN.append(img.shape)
cv2.waitKey = lambda ms=0: ord("q") if now() > 13.0 else -1
cv2.destroyAllWindows = lambda: None
cv2.getWindowProperty = lambda *a: 1.0
sys.argv = ["ellipsis.py", "--lang", "en", "--level", "beginner", "--topic", "your day"]

code = ellipsis.main()
print("\nexit code:", code, "| frames drawn:", len(SHOWN), "| frame size:", SHOWN[-1] if SHOWN else None)
print("audio sent to speech recognition (seconds):", [round(h, 2) for h in HEARD])
assert code == 0
assert SHOWN and SHOWN[-1] == (480, 1160, 3)
assert len(HEARD) == 1, "expected exactly one answer (no cut-off during the look-away pause)"
assert 3.5 < HEARD[0] < 5.5, "the whole turn, both parts, should go to speech recognition"
print("SMOKE TEST PASSED")
