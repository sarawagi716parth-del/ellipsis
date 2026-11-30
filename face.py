"""Eyes: reads the webcam and turns your face into a few numbers.

Uses Google's MediaPipe Face Landmarker (478 points on the face). Nothing is
recorded: no pictures and no video are saved anywhere.

Numbers it gives (all from Step 1 of the project, tested on a real laptop):
  mouth   how open the mouth is (0 = closed)
  motion  how much the mouth moved in the last 0.4 seconds
  gx, gy  where the eyes point (0 = straight ahead)
  turn    how far the head is turned (0 = facing the camera)
"""

import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

# Makes the "msmf" Windows camera driver open quickly. Must be set before cv2 loads.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Landmark numbers in MediaPipe's 478-point face mesh.
UPPER_LIP_INNER, LOWER_LIP_INNER = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 78, 308
R_EYE_OUTER, R_EYE_INNER = 33, 133
L_EYE_INNER, L_EYE_OUTER = 362, 263
R_IRIS_CENTER, L_IRIS_CENTER = 468, 473
R_LID_TOP, R_LID_BOTTOM = 159, 145
L_LID_TOP, L_LID_BOTTOM = 386, 374
NOSE_TIP = 1
CHEEK_A, CHEEK_B = 234, 454


def _pt(lm, i, w, h):
    p = lm[i]
    return np.array([p.x * w, p.y * h], dtype=float)


def mouth_open_ratio(lm, w, h):
    """Gap between the inner lips divided by mouth width. 0 = closed."""
    top = _pt(lm, UPPER_LIP_INNER, w, h)
    bottom = _pt(lm, LOWER_LIP_INNER, w, h)
    left = _pt(lm, MOUTH_LEFT, w, h)
    right = _pt(lm, MOUTH_RIGHT, w, h)
    width = float(np.linalg.norm(right - left))
    if width < 1e-6:
        return 0.0
    return float(np.linalg.norm(bottom - top) / width)


def _one_eye(lm, w, h, iris, corner_a, corner_b, lid_top, lid_bottom):
    iris_p = _pt(lm, iris, w, h)
    a = _pt(lm, corner_a, w, h)
    b = _pt(lm, corner_b, w, h)
    eye_vec = b - a
    eye_len2 = float(np.dot(eye_vec, eye_vec))
    if eye_len2 < 1e-6:
        return None, None
    horizontal = float(np.dot(iris_p - a, eye_vec) / eye_len2)
    top = _pt(lm, lid_top, w, h)
    bottom = _pt(lm, lid_bottom, w, h)
    lid_gap = float(np.linalg.norm(bottom - top))
    if lid_gap / (eye_len2 ** 0.5) < 0.12:  # blinking: vertical number is unreliable
        return horizontal, None
    vertical = float((iris_p[1] - top[1]) / (bottom[1] - top[1]))
    return horizontal, vertical


def gaze_numbers(lm, w, h):
    """(gaze_x, gaze_y), both 0 when looking straight ahead. gaze_y is None during a blink."""
    hr, vr = _one_eye(lm, w, h, R_IRIS_CENTER, R_EYE_OUTER, R_EYE_INNER, R_LID_TOP, R_LID_BOTTOM)
    hl, vl = _one_eye(lm, w, h, L_IRIS_CENTER, L_EYE_INNER, L_EYE_OUTER, L_LID_TOP, L_LID_BOTTOM)
    hs = [v for v in (hr, hl) if v is not None]
    vs = [v for v in (vr, vl) if v is not None]
    gaze_x = (float(np.mean(hs)) - 0.5) * 2 if hs else 0.0
    gaze_y = (float(np.mean(vs)) - 0.5) * 2 if vs else None
    return gaze_x, gaze_y


def head_turn(lm, w, h):
    """0 = facing the camera. Moves toward -1 or +1 as the head turns."""
    nose = _pt(lm, NOSE_TIP, w, h)[0]
    a = _pt(lm, CHEEK_A, w, h)[0]
    b = _pt(lm, CHEEK_B, w, h)[0]
    span = b - a
    if abs(span) < 1e-6:
        return 0.0
    return float(((nose - a) / span - 0.5) * 2)


class LipMotion:
    """How much the mouth opening varied over the last few tenths of a second."""

    def __init__(self, seconds=0.4):
        self.seconds = seconds
        self.buf = deque()

    def update(self, t, value):
        self.buf.append((t, value))
        while self.buf and t - self.buf[0][0] > self.seconds:
            self.buf.popleft()
        if len(self.buf) < 3:
            return 0.0
        return float(np.std([v for _, v in self.buf]))

    def reset(self):
        self.buf.clear()


def open_camera(index=0, backend="msmf", fmt="default"):
    """backend: dshow, msmf or auto. msmf gave about 30 fps on the owner's laptop, dshow 16."""
    cap = None
    if backend == "dshow" and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif backend == "msmf" and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        if fmt != "default":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def ensure_face_model(path):
    """Download the face model (about 3.6 MB) the first time."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the face model (about 4 MB)...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(path)
    return path


class FaceReader:
    """Runs the face model on one camera frame at a time."""

    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1))
        self.t0 = time.monotonic()
        self.last_ts = -1
        self.lips = LipMotion(0.4)

    def read(self, frame, now):
        """Returns a dict of face numbers, or None when no face is found."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = int((now - self.t0) * 1000)
        if ts <= self.last_ts:  # the model needs strictly increasing time stamps
            ts = self.last_ts + 1
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        if not result.face_landmarks:
            self.lips.reset()
            return None
        lm = result.face_landmarks[0]
        mouth = mouth_open_ratio(lm, w, h)
        motion = self.lips.update(now, mouth)
        gx, gy = gaze_numbers(lm, w, h)
        turn = head_turn(lm, w, h)
        return {"mouth": mouth, "motion": motion, "gx": gx, "gy": gy, "turn": turn, "lm": lm}

    def close(self):
        try:
            self.landmarker.close()
        except Exception:
            pass
