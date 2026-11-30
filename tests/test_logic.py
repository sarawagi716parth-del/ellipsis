"""Offline tests for the pure logic. No camera, microphone or model needed.

    python tests/test_logic.py
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import brain  # noqa: E402
import packs  # noqa: E402
from speech import SentenceSplitter, ThinkFilter, clean_for_speech  # noqa: E402
from turn import TurnJudge, compute_patience  # noqa: E402

FACING = {"face": True, "head_away": False, "gaze_away": False, "lips": False, "mouth_open": False}
AWAY = dict(FACING, gaze_away=True)
NO_FACE = dict(FACING, face=False)


def run(timeline, step=0.032):
    """timeline: list of (seconds, speech, cues). Returns (events with times, judge)."""
    judge, t, out = TurnJudge(plain_wait=1.0), 0.0, []
    for dur, speech, cues in timeline:
        end = t + dur
        while t < end - 1e-9:
            patience, _ = compute_patience(cues, judge.silence(t), 1.0)
            for e in judge.feed(t, speech, patience):
                out.append((round(t, 2), e))
            t += step
    return out, judge


def test_hesitant_pause_is_not_cut_off():
    events, judge = run([(1.5, True, FACING), (2.0, False, AWAY), (1.0, True, FACING), (2.0, False, FACING)])
    names = [e for _, e in events]
    assert names[0] == "start"
    assert "avoided" in names, names           # a 1 s timer would have cut in during the 2 s look-away pause
    assert names.count("end") == 1, names       # only one answer, after the real finish
    end_t = [t for t, e in events if e == "end"][0]
    assert 5.1 <= end_t <= 5.4, end_t           # 4.5 s of turn + about 0.7 s quick answer
    assert judge.avoided == 1


def test_clean_finish_is_fast():
    events, _ = run([(1.0, True, FACING), (1.5, False, FACING)])
    end_t = [t for t, e in events if e == "end"][0]
    assert 1.65 <= end_t <= 1.8, end_t           # answers after about 0.7 s, faster than a 1 s timer


def test_cough_is_ignored():
    events, _ = run([(0.1, True, FACING), (1.5, False, FACING)])
    assert [e for _, e in events] == ["start", "discard"], events


def test_no_face_acts_like_plain_timer():
    events, _ = run([(1.0, True, NO_FACE), (1.5, False, NO_FACE)])
    end_t = [t for t, e in events if e == "end"][0]
    assert 1.95 <= end_t <= 2.1, end_t


def test_lips_still_moving_waits_longer():
    lips = dict(FACING, lips=True)
    assert compute_patience(lips, 0.6, 1.0)[0] == 1.7
    assert compute_patience(lips, 0.2, 1.0)[0] == 0.7   # ignored until the mouth has settled
    assert compute_patience(AWAY, 0.0, 1.0)[0] == 3.2


def test_sentence_splitter_streaming():
    sp = SentenceSplitter()
    out = []
    for piece in ["Hello", " there! How", " are you", " today? I am", " fine"]:
        out += sp.push(piece)
    out += sp.flush()
    assert out == ["Hello there!", "How are you today?", "I am fine"], out


def test_sentence_splitter_hindi_and_chinese():
    sp = SentenceSplitter()
    out = sp.push("नमस्ते। आप कैसे हैं?") + sp.flush()
    assert out == ["नमस्ते।", "आप कैसे हैं?"], out
    sp = SentenceSplitter()
    out = sp.push("你好。你今天怎么样？") + sp.flush()
    assert out == ["你好。", "你今天怎么样？"], out


def test_think_filter_and_cleaning():
    tf = ThinkFilter()
    text = "".join(tf.feed(p) for p in ["<thi", "nk>secret plan</th", "ink>Hi **there** 😀!"]) + tf.flush()
    assert clean_for_speech(text) == "Hi there !", repr(clean_for_speech(text))


def test_pick_voice_prefers_medium():
    catalog = {"hi_IN-pratham-low": {"quality": "low"}, "hi_IN-pratham-medium": {"quality": "medium"},
               "hi_IN-rohan-medium": {"quality": "medium"}}
    lang = {"voices": ["hi_IN-priyamvada", "hi_IN-pratham", "hi_IN-"]}
    assert packs.pick_voice(catalog, lang) == "hi_IN-pratham-medium"
    assert packs.pick_voice(catalog, {"voices": ["xx_XX-"]}) is None


def test_languages_file():
    langs = packs.load_languages()
    assert len(langs) >= 20
    assert packs.find_language(langs, "hi")["name"] == "Hindi"
    for lang in langs:
        assert lang["voices"] and lang["whisper"] and lang["script"] in ("latin", "indic", "cjk", "arabic")


class FakeOllama(BaseHTTPRequestHandler):
    """Answers like Ollama does: one JSON object per line. Rejects 'think' once, like an old model."""
    rejected = False

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"name": "qwen3.5:2b-q4_K_M"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "think" in payload and not FakeOllama.rejected:
            FakeOllama.rejected = True
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":"model does not support thinking"}')
            return
        self.send_response(200)
        self.end_headers()
        for piece in ["Hi", " there.", " What did", " you eat?"]:
            self.wfile.write((json.dumps({"message": {"content": piece}, "done": False}) + "\n").encode())
        self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())


def test_brain_streaming_against_fake_ollama():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    old = brain.BASE
    brain.BASE = f"http://127.0.0.1:{server.server_port}"
    try:
        assert brain.is_running()
        assert brain.has_model("qwen3.5:2b-q4_K_M")
        text = "".join(brain.chat_stream("qwen3.5:2b-q4_K_M", [{"role": "user", "content": "hi"}]))
        assert text == "Hi there. What did you eat?", text
        assert FakeOllama.rejected  # the retry without 'think' worked
    finally:
        brain.BASE = old
        server.shutdown()


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as exc:
                failed += 1
                print("FAIL", name, exc)
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
