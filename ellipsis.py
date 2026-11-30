"""
Ellipsis: an offline speaking partner that waits while you think.

    python ellipsis.py

1. Pick a language pack (its voice downloads once).
2. Look at the screen with your mouth closed for 3 seconds (calibration).
3. Ellipsis greets you and asks a question. Answer out loud.
   Pause to think whenever you like: if you look away or your mouth is still
   moving, it waits. When you look back at the screen and close your mouth,
   it answers quickly.

Everything runs on this laptop: speech recognition (Whisper), the AI (Qwen3.5 2B
through Ollama), the voice (Piper) and the face tracking (MediaPipe). No audio
or video is saved or sent anywhere.

Keys in the window:  q quit   r recalibrate   p switch the plain 1-second timer on/off
"""

import argparse
import os
import queue
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

import brain
import packs
from speech import CHUNK, SAMPLE_RATE, SentenceSplitter, ThinkFilter, clean_for_speech, play
from turn import Smooth, TurnJudge, compute_patience, evaluate_cues, make_baseline
from ui import BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, WHITE, YELLOW, Painter, draw_panel, draw_view

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "qwen3.5:2b-q4_K_M"
WINDOW = "Ellipsis  (q quit, r recalibrate, p plain timer)"

from prompts import GREETING_REQUEST, LEVELS, OPTIONS, TOPICS, system_prompt  # noqa: E402


# ======================================================================
# The conversation: runs on two background threads so the camera never freezes.
#   thinker: speech-to-text, then the AI writes the answer sentence by sentence
#   speaker: turns each sentence into audio and plays it
# ======================================================================

class Conversation:
    def __init__(self, ears, voice, model, lang, level, topic, options, player=play, chat=None):
        self.ears, self.voice, self.model = ears, voice, model
        self.lang, self.topic, self.options = lang, topic, options
        self.player = player
        self.chat = chat or brain.chat_stream
        self.system = system_prompt("Ellipsis", lang["name"], level)
        self.history = []
        self.events = queue.Queue()
        self.jobs = queue.Queue()
        self.say = queue.Queue()
        self.current = 0          # id of the answer that is still wanted
        self.running = True
        self.threads = [threading.Thread(target=self._think_loop, daemon=True),
                        threading.Thread(target=self._speak_loop, daemon=True)]
        for t in self.threads:
            t.start()

    # ---- called from the main loop
    def greet(self):
        self.current += 1
        self.jobs.put(("greet", self.current, None))
        return self.current

    def reply(self, audio):
        self.current += 1
        self.jobs.put(("reply", self.current, audio))
        return self.current

    def cancel(self):
        self.current += 1

    def stop(self):
        self.running = False
        self.current += 1
        self.jobs.put(None)
        self.say.put(None)

    # ---- background work
    def _alive(self, jid):
        return self.running and jid == self.current

    def _think_loop(self):
        while self.running:
            item = self.jobs.get()
            if item is None:
                return
            kind, jid, audio = item
            if not self._alive(jid):
                continue
            try:
                if kind == "greet":
                    request = GREETING_REQUEST.format(language=self.lang["name"], topic=self.topic)
                    self._answer(jid, {"role": "user", "content": request}, keep_user=False)
                    continue
                started = time.monotonic()
                text = self.ears.transcribe(audio, self.lang["whisper"])
                if not self._alive(jid):
                    continue
                self.events.put(("heard", jid, text, time.monotonic() - started))
                if not text:
                    self.events.put(("nothing", jid))
                    continue
                self._answer(jid, {"role": "user", "content": text}, keep_user=True)
            except Exception as exc:
                self.events.put(("error", jid, f"{type(exc).__name__}: {exc}"))

    def _answer(self, jid, user_msg, keep_user):
        messages = [{"role": "system", "content": self.system}] + self.history[-12:] + [user_msg]
        splitter, thinker = SentenceSplitter(), ThinkFilter()
        shown, spoken = "", []

        def send(sentences):
            for s in sentences:
                s = clean_for_speech(s)
                if s:
                    spoken.append(s)
                    self.say.put((jid, s))

        for piece in self.chat(self.model, messages, self.options, should_stop=lambda: not self._alive(jid)):
            piece = thinker.feed(piece)
            if not piece:
                continue
            shown += piece
            self.events.put(("ai_text", jid, shown))
            send(splitter.push(piece))
        if not self._alive(jid):
            return
        tail = thinker.flush()
        if tail:
            shown += tail
            send(splitter.push(tail))
        send(splitter.flush())
        final = " ".join(spoken).strip()
        if not final:
            self.events.put(("error", jid, "The AI gave an empty answer. Try again."))
            return
        self.events.put(("ai_text", jid, final))
        # End marker: the speaker saves the exchange to memory only after it was spoken.
        self.say.put((jid, ("END", user_msg if keep_user else None, final)))

    def _speak_loop(self):
        while self.running:
            item = self.say.get()
            if item is None:
                return
            jid, payload = item
            if not self._alive(jid):
                continue
            if isinstance(payload, tuple):
                _, user_msg, final = payload
                if user_msg:
                    self.history.append(user_msg)
                self.history.append({"role": "assistant", "content": final})
                self.events.put(("done", jid))
                continue
            try:
                audio, rate = self.voice.synth(payload)
            except Exception as exc:
                self.events.put(("error", jid, f"Voice problem: {exc}"))
                continue
            if audio is None or not self._alive(jid):
                continue
            self.events.put(("speaking", jid))
            self.player(audio, rate, lambda: not self.running)
            self.events.put(("spoken", jid))


# ======================================================================
# Start-up helpers
# ======================================================================

def parse_args():
    ap = argparse.ArgumentParser(description="Ellipsis: offline speaking practice that waits while you think")
    ap.add_argument("--lang", help="language id or name, for example en, hi, es, fr (skips the menu)")
    ap.add_argument("--level", choices=list(LEVELS), help="beginner, intermediate or advanced (skips the question)")
    ap.add_argument("--topic", help="what to talk about (default: a random everyday topic)")
    ap.add_argument("--model", default=None,
                    help="Ollama model (default: the best one already installed, else qwen3.5:2b-q4_K_M)")
    ap.add_argument("--asr", default="base", help="Whisper size: tiny, base or small (default base; small is more accurate but slower)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["dshow", "msmf", "auto"], default="msmf")
    ap.add_argument("--no-camera", action="store_true", help="audio only (plain timer, no face cues)")
    ap.add_argument("--mic", type=int, default=None, help="microphone number (see --list-mics)")
    ap.add_argument("--list-mics", action="store_true", help="print the microphones and stop")
    ap.add_argument("--vad", type=float, default=0.5, help="voice probability that counts as speech")
    ap.add_argument("--calib", type=float, default=3.0, help="seconds of calibration")
    ap.add_argument("--plain-wait", type=float, default=1.0, help="silence a normal assistant waits")
    ap.add_argument("--base-wait", type=float, default=0.7, help="Ellipsis's shortest wait")
    ap.add_argument("--away-extra", type=float, default=2.5, help="extra wait while you look away")
    ap.add_argument("--lips-extra", type=float, default=1.0)
    ap.add_argument("--open-extra", type=float, default=0.6)
    ap.add_argument("--max-wait", type=float, default=4.0, help="Ellipsis never waits longer than this")
    return ap.parse_args()


def ask_level():
    print("\nYour level:  1. beginner   2. intermediate   3. advanced")
    answer = input("Type 1, 2 or 3 and press Enter (Enter = 1): ").strip()
    return {"2": "intermediate", "3": "advanced"}.get(answer, "beginner")


def ensure_model(name):
    if not brain.is_running():
        print("\nOllama is not running.")
        print("Open the Ollama app from the Start menu (or run:  ollama serve), then run Ellipsis again.")
        sys.exit(1)
    if brain.has_model(name):
        return
    print(f"\nDownloading the AI model {name} (about 2 GB, one time only)...")
    last = [0.0]

    def progress(status, done, total):
        now = time.monotonic()
        if total and done and now - last[0] > 1.0:
            last[0] = now
            sys.stdout.write(f"\r  {status}: {done / 1e9:.2f} of {total / 1e9:.2f} GB   ")
            sys.stdout.flush()

    brain.pull(name, progress)
    print("\nModel ready.")


def face_model_path():
    for p in (HERE / "face_landmarker.task", HERE / "models" / "face_landmarker.task"):
        if p.exists():
            return p
    import face
    return face.ensure_face_model(HERE / "models" / "face_landmarker.task")


def fmt_secs(values):
    return f"{np.mean(values):.1f} s" if values else "-"


# ======================================================================
# Main loop
# ======================================================================

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = parse_args()

    try:
        import sounddevice as sd
        from pysilero_vad import SileroVoiceActivityDetector
    except Exception as exc:
        print("A package is missing:", exc)
        print("Fix:  pip install -r requirements.txt")
        return 1
    if args.list_mics:
        print(sd.query_devices())
        print("\nUse the number at the start of the line, for example:  python ellipsis.py --mic 1")
        return 0

    print("=" * 60)
    print(" ELLIPSIS  - offline speaking practice that waits while you think")
    print("=" * 60)

    # 1. Language pack
    langs = packs.load_languages()
    lang = packs.choose_language(langs, args.lang)
    voice_path = packs.installed_voice(lang)
    if voice_path is None:
        try:
            voice_path = packs.download_pack(lang)
        except Exception as exc:
            print(f"\nCould not download the {lang['name']} pack: {exc}")
            print("Check the internet connection and try again, or pick another language.")
            return 1
    level = args.level or ask_level()
    topic = args.topic or random.choice(TOPICS)

    # 2. The AI model (Ollama): use one that is already installed if possible
    if not brain.is_running():
        print("\nOllama is not running.")
        print("Open the Ollama app from the Start menu (or run:  ollama serve), then run Ellipsis again.")
        return 1
    args.model = args.model or brain.pick_installed_model()
    print(f"AI model: {args.model}")
    ensure_model(args.model)

    # 3. Ears, mouth, brain
    from speech import Ears, Mic, Voice
    print(f"\nLoading speech recognition (Whisper {args.asr}; downloads about 145 MB the first time)...")
    ears = Ears(args.asr)
    print("Loading the voice...")
    voice = Voice(voice_path)
    print("Waking up the AI model...")
    threading.Thread(target=lambda: brain.load(args.model), daemon=True).start()

    # 4. Eyes (optional: falls back to audio only)
    reader = cap = None
    camera_note = "Camera off: audio-only mode"
    if not args.no_camera:
        try:
            import face
            reader = face.FaceReader(face_model_path())
            cap = face.open_camera(args.camera, args.backend)
            if not cap.isOpened():
                raise RuntimeError(f"could not open camera {args.camera} (close other apps using it, or try --camera 1)")
        except Exception as exc:
            print("Camera problem:", exc)
            print("Continuing in audio-only mode.")
            if reader:
                reader.close()
            reader = None
            cap = None
            camera_note = "Camera not available: audio-only mode"

    # 5. Microphone
    try:
        vad = SileroVoiceActivityDetector()
        mic = Mic(args.mic)
        mic.start()
    except Exception as exc:
        print("\nCould not open the microphone:", exc)
        print("Run  python ellipsis.py --list-mics  and pick a number with  --mic N")
        return 1

    conv = Conversation(ears, voice, args.model, lang, level, topic, OPTIONS)
    painter = Painter(lang.get("script", "latin"))

    judge = TurnJudge(plain_wait=args.plain_wait)
    sm_mouth, sm_gx, sm_gy, sm_turn = Smooth(0.3), Smooth(0.4), Smooth(0.4), Smooth(0.3)
    base = None
    calib, calib_start = [], None
    preroll = deque(maxlen=int(0.5 * SAMPLE_RATE / CHUNK))
    utter = []
    vad_run = 0
    mute_until = 0.0
    last_face_t = -10.0
    sig = None
    plain_mode = False
    phase = "calibrating" if reader else "greeting"
    if phase == "greeting":
        conv.greet()
    user_text, ai_text = "", ""
    banner = None  # (text, colour, expires)
    early = 0
    reply_times = []
    turn_end_t = None
    patience, why = args.plain_wait, ["starting"]
    cues = {"face": False}
    frames_drawn = 0

    def show(text, colour, seconds=4.0):
        nonlocal banner
        banner = (text, colour, time.monotonic() + seconds)

    def submit(t):
        nonlocal phase, turn_end_t, ai_text
        conv.reply(np.concatenate(utter))
        phase = "thinking"
        turn_end_t = t
        ai_text = ""

    print(f"\nReady. Language: {lang['name']}   Level: {level}   Topic: {topic}")
    print("A window opens. Look at the screen with your mouth closed for 3 seconds." if reader
          else "Audio-only mode: speak after Ellipsis greets you.")
    print("Press q in the window to stop.\n")

    try:
        while True:
            frame = None
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    frame = None
            now = time.monotonic()

            # ---- eyes
            sig = reader.read(frame, now) if (reader is not None and frame is not None) else None
            if sig:
                last_face_t = now
                sm_mouth.add(now, sig["mouth"])
                sm_gx.add(now, sig["gx"])
                sm_gy.add(now, sig["gy"])
                sm_turn.add(now, sig["turn"])
            face_ok = reader is not None and (now - last_face_t) < 0.3

            # ---- news from the conversation threads
            while True:
                try:
                    ev = conv.events.get_nowait()
                except queue.Empty:
                    break
                kind, jid = ev[0], ev[1]
                if jid != conv.current:
                    continue
                if kind == "heard":
                    user_text = ev[2] or user_text
                    if ev[2]:
                        print(f"You: {ev[2]}")
                elif kind == "nothing":
                    phase = "listening"
                    judge.reset()
                    utter = []
                    show("I didn't catch that. Could you say it again?", YELLOW)
                elif kind == "ai_text":
                    ai_text = ev[2]
                elif kind == "speaking":
                    if phase != "speaking":
                        phase = "speaking"
                        if turn_end_t is not None:
                            reply_times.append(now - turn_end_t)
                            turn_end_t = None
                elif kind == "spoken":
                    mute_until = now + 0.35
                elif kind == "done":
                    print(f"Ellipsis: {ai_text}\n")
                    phase = "listening"
                    mute_until = now + 0.4
                    judge.reset()
                    utter = []
                    vad_run = 0
                    vad.reset()
                elif kind == "error":
                    print("Problem:", ev[2])
                    conv.cancel()
                    phase = "listening"
                    judge.reset()
                    utter = []
                    show("Something went wrong. Please speak again.", RED)

            # ---- ears: microphone pieces
            batch = []
            for t_c, chunk in mic.drain():
                if phase in ("speaking", "greeting") or t_c < mute_until:
                    vad_run = 0
                    preroll.clear()
                    continue
                prob = float(vad(chunk.tobytes()))
                vad_run = vad_run + 1 if prob >= args.vad else 0
                batch.append((t_c, vad_run >= 2, chunk))
            speaking_now = vad_run >= 2

            # ---- calibration (3 seconds: face on screen, mouth closed, quiet)
            if phase == "calibrating":
                if sig is not None and not speaking_now:
                    if calib_start is None:
                        calib_start = now
                    calib.append((sig["mouth"], sig["motion"], sig["gx"], sig["gy"], sig["turn"]))
                elif sig is None or speaking_now:
                    calib_start = None
                    calib = []
                if calib_start is not None and now - calib_start >= args.calib and len(calib) >= 15:
                    base = make_baseline(calib)
                    calib, calib_start = [], None
                    phase = "greeting"
                    conv.greet()

            # ---- how long to wait right now
            if base is not None and reader is not None:
                cues = evaluate_cues(base, sm_mouth.median(), sig["motion"] if sig else None,
                                     sm_gx.median(), sm_gy.median(), sm_turn.median(), face_ok)
            else:
                cues = {"face": False}
            sil = judge.silence(now)
            if plain_mode:
                patience, why = args.plain_wait, ["plain 1-second timer (press p to switch back)"]
            elif reader is None:
                patience, why = 1.2, ["audio only"]
            else:
                patience, why = compute_patience(cues, sil, args.plain_wait, args.base_wait, args.away_extra,
                                                 args.lips_extra, args.open_extra, args.max_wait)

            # ---- the turn judge
            for t_c, spk, chunk in batch:
                if phase == "listening":
                    if judge.active:
                        utter.append(chunk)
                    elif spk:  # a new turn: keep the half second before it, so the first word is not cut
                        utter = list(preroll) + [chunk]
                        preroll.clear()
                    else:
                        preroll.append(chunk)
                    for e in judge.feed(t_c, spk, patience):
                        if e == "avoided":
                            show("A normal 1-second timer would have cut you off here", GREEN)
                        elif e == "discard":
                            utter = []
                        elif e == "end":
                            submit(t_c)
                elif phase == "thinking":
                    utter.append(chunk)
                    if spk:  # still talking: drop the answer and keep listening
                        conv.cancel()
                        judge.resume(t_c)
                        phase = "listening"
                        early += 1
                        turn_end_t = None
                        show("Sorry, you were still talking. Go on.", ORANGE)
            if not batch and phase == "listening":
                for e in judge.feed(now, False, patience):
                    if e == "discard":
                        utter = []
                    elif e == "end":
                        submit(now)
            sil = judge.silence(now)

            # ---- what the screen says
            if phase == "calibrating":
                status = ("LOOK AT THE SCREEN, MOUTH CLOSED", YELLOW)
            elif phase == "greeting":
                status = ("GETTING READY...", ORANGE)
            elif phase == "thinking":
                status = ("THINKING...", ORANGE)
            elif phase == "speaking":
                status = ("SPEAKING", PURPLE)
            elif not judge.active:
                status = ("YOUR TURN. SPEAK WHEN READY", WHITE)
            elif speaking_now:
                status = ("LISTENING", BLUE)
            elif patience > args.plain_wait + 0.2:
                status = ("YOU'RE THINKING. I'LL WAIT.", GREEN)
            else:
                status = ("LISTENING", BLUE)

            if banner and banner[2] < now:
                banner = None
            info = {
                "lang_line": f"{lang['name']}  |  {level}  |  offline",
                "status": status, "silence": sil, "patience": patience, "why": why, "cues": cues,
                "user_text": user_text, "ai_text": ai_text, "face_ok": face_ok,
                "camera_note": camera_note,
                "banner": (banner[0], banner[1]) if banner else None,
                "stats": {"turns": judge.turns, "avoided": judge.avoided, "early": early,
                          "reply": fmt_secs(reply_times), "mode": "plain 1 s timer" if plain_mode else "Ellipsis"},
            }
            if phase == "calibrating":
                info["progress"] = 0.0 if calib_start is None else (now - calib_start) / args.calib
                info["progress_note"] = "Hold still for 3 seconds..." if calib_start else "Waiting for your face and for quiet..."
            cv2.imshow(WINDOW, np.hstack([draw_view(frame, info), draw_panel(painter, info)]))

            key = cv2.waitKey(1 if cap is not None else 15) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                plain_mode = not plain_mode
                show("Plain 1-second timer ON (like normal assistants)" if plain_mode
                     else "Ellipsis mode ON (camera decides how long to wait)", GRAY)
            if key == ord("r") and reader is not None:
                conv.cancel()
                base, calib, calib_start = None, [], None
                judge.reset()
                utter = []
                phase = "calibrating"
            frames_drawn += 1
            if frames_drawn > 30:  # the window was closed with the X button
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    finally:
        conv.stop()
        mic.stop()
        if cap is not None:
            cap.release()
        if reader is not None:
            reader.close()
        cv2.destroyAllWindows()

    print("\n----- Session summary -----")
    print(f"your turns: {judge.turns}")
    print(f"interruptions avoided (a normal 1-second timer would have cut you off): {judge.avoided}")
    print(f"times Ellipsis started answering too early: {early}")
    print(f"average time from the end of your turn to Ellipsis's voice: {fmt_secs(reply_times)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
