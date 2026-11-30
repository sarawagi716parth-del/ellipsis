"""Judge: decides when you have finished speaking.

A normal voice assistant answers after about 1 second of silence. That cuts off
people who pause to think, which is exactly what language learners do.

Ellipsis also looks at your face while you are silent:
  looking away or head turned  -> you are probably thinking, wait longer
  lips moving or mouth open    -> you are probably mid-sentence, wait longer
  looking at the screen, mouth closed -> you are done, answer quickly

Pure logic, no camera or microphone, so it can be tested on its own
(see tests/test_logic.py).
"""

from collections import deque

import numpy as np


class Smooth:
    """Keeps the last few tenths of a second of a number; gives the middle value."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.buf = deque()

    def add(self, t, value):
        if value is not None:
            self.buf.append((t, value))
        while self.buf and t - self.buf[0][0] > self.seconds:
            self.buf.popleft()

    def median(self):
        if not self.buf:
            return None
        return float(np.median([v for _, v in self.buf]))

    def clear(self):
        self.buf.clear()


def make_baseline(samples):
    """samples: list of (mouth, motion, gaze_x, gaze_y or None, head_turn), taken while the
    person looks at the screen with a closed mouth, in silence (the 3-second calibration)."""
    mouth = np.array([s[0] for s in samples], dtype=float)
    lip = np.array([s[1] for s in samples], dtype=float)
    gx = np.array([s[2] for s in samples], dtype=float)
    gy_list = [s[3] for s in samples if s[3] is not None]
    turn = np.array([s[4] for s in samples], dtype=float)
    mouth_med = float(np.median(mouth))
    mouth_spread = float(np.percentile(mouth, 95)) - mouth_med
    return {
        "mouth": mouth_med,
        "mouth_delta": max(0.03, 2.0 * mouth_spread),
        "lip_thr": max(0.005, 1.5 * float(np.percentile(lip, 95)) + 0.002),
        "gx": float(np.median(gx)),
        "gy": float(np.median(gy_list)) if gy_list else 0.0,
        "turn": float(np.median(turn)),
    }


def evaluate_cues(base, mouth, lip, gx, gy, turn, face_ok, gaze_x_thr=0.20, gaze_y_thr=0.30, head_thr=0.5):
    """Turn smoothed face numbers into yes/no cues, judged against the person's own baseline.

    When the head is turned far, lip and gaze numbers are unreliable (found in Step 1),
    so they are ignored and the person simply counts as looking away.
    """
    cues = {"face": bool(face_ok), "head_away": False, "gaze_away": False, "lips": False, "mouth_open": False}
    if not face_ok or base is None or turn is None:
        return cues
    cues["head_away"] = abs(turn - base["turn"]) > head_thr
    if cues["head_away"]:
        return cues
    if gx is not None and abs(gx - base["gx"]) > gaze_x_thr:
        cues["gaze_away"] = True
    if gy is not None and abs(gy - base["gy"]) > gaze_y_thr:
        cues["gaze_away"] = True
    cues["lips"] = lip is not None and lip > base["lip_thr"]
    cues["mouth_open"] = mouth is not None and mouth > base["mouth"] + base["mouth_delta"]
    return cues


def compute_patience(cues, silence, fallback, base_wait=0.7, away_extra=2.5,
                     lips_extra=1.0, open_extra=0.6, max_wait=4.0, settle=0.5):
    """How many seconds of silence Ellipsis waits before it answers. Returns (seconds, reasons)."""
    if not cues["face"]:
        return fallback, ["no face: normal timer"]
    total = base_wait
    why = []
    if cues["head_away"]:
        total += away_extra
        why.append(f"head turned +{away_extra:.1f}s")
    elif cues["gaze_away"]:
        total += away_extra
        why.append(f"looking away +{away_extra:.1f}s")
    elif silence >= settle:
        # Mouth shapes are only trusted once the closing movement after the last word is over.
        if cues["lips"]:
            total += lips_extra
            why.append(f"lips moving +{lips_extra:.1f}s")
        if cues["mouth_open"]:
            total += open_extra
            why.append(f"mouth open +{open_extra:.1f}s")
    if not why:
        why.append("facing screen, mouth closed")
    return min(total, max_wait), why


class TurnJudge:
    """Tracks one learner turn and says when it is over.

    feed() is called for every 32 ms piece of microphone audio (speech = True/False).
    It returns a list of events:
      "start"    the learner started talking
      "avoided"  the learner started again after a pause long enough that a normal
                 1-second timer would already have cut them off
      "end"      Ellipsis decides the learner has finished: time to answer
      "discard"  the sound was too short to be speech (a cough or a click)
    """

    def __init__(self, plain_wait=1.0, min_speech=0.3, max_turn=25.0):
        self.plain_wait = plain_wait
        self.min_speech = min_speech
        self.max_turn = max_turn
        self.active = False
        self.last_speech = None
        self.turn_start = None
        self.speech_time = 0.0
        self.plain_crossed = False
        self.turns = 0
        self.avoided = 0

    def silence(self, t):
        if not self.active or self.last_speech is None:
            return 0.0
        return max(0.0, t - self.last_speech)

    def feed(self, t, speech, patience, chunk_seconds=0.032):
        events = []
        if speech:
            if not self.active:
                self.active = True
                self.turns += 1
                self.turn_start = t
                self.speech_time = 0.0
                events.append("start")
            elif self.plain_crossed:
                self.avoided += 1
                events.append("avoided")
            self.plain_crossed = False
            self.last_speech = t
            self.speech_time += chunk_seconds
            if t - self.turn_start >= self.max_turn:
                events.append("end")
                self._close()
            return events
        if not self.active:
            return events
        sil = t - self.last_speech
        if sil >= self.plain_wait:
            self.plain_crossed = True
        if sil >= patience:
            events.append("end" if self.speech_time >= self.min_speech else "discard")
            self._close()
        return events

    def resume(self, t):
        """The learner spoke again while Ellipsis was preparing its answer: give the floor back."""
        self.active = True
        self.last_speech = t
        self.plain_crossed = False
        if self.turn_start is None:
            self.turn_start = t

    def _close(self):
        self.active = False
        self.plain_crossed = False

    def reset(self):
        self._close()
        self.last_speech = None
        self.turn_start = None
        self.speech_time = 0.0
