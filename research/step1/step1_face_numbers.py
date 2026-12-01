"""
Ellipsis - Step 1: face numbers

What this does
--------------
Opens your webcam, finds your face, and shows live numbers on screen:

  mouth_open   how open your mouth is (0 = closed)
  lip_motion   how much your mouth moved in the last 0.6 seconds
  gaze_x       where your eyes point sideways (0 = straight at the camera)
  gaze_y       where your eyes point up/down  (0 = straight, negative = up)
  head_turn    how far your head is turned    (0 = facing the camera)
  ms           how long the face model took for this frame

Privacy: nothing is recorded. No pictures, no audio. The only thing saved is a
small CSV file of these numbers (face_numbers_log.csv) so we can tune later.

How to run (from the folder that holds this file and face_landmarker.task):
    python step1_face_numbers.py

Press q (or Esc) in the video window to stop. A summary prints at the end.

All thresholds below are first guesses. The point of this step is to SEE the
numbers and find out which values mean "talking", "thinking" and "looking away"
for your own face.
"""

import argparse
import csv
import os
import sys
import time

# Makes the "msmf" Windows camera driver open quickly. Must be set before cv2 loads.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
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
    """One landmark as a point in pixels."""
    p = lm[i]
    return np.array([p.x * w, p.y * h], dtype=float)


def mouth_open_ratio(lm, w, h):
    """Gap between inner lips divided by mouth width. 0 = closed."""
    top = _pt(lm, UPPER_LIP_INNER, w, h)
    bottom = _pt(lm, LOWER_LIP_INNER, w, h)
    left = _pt(lm, MOUTH_LEFT, w, h)
    right = _pt(lm, MOUTH_RIGHT, w, h)
    width = float(np.linalg.norm(right - left))
    if width < 1e-6:
        return 0.0
    return float(np.linalg.norm(bottom - top) / width)


def _one_eye(lm, w, h, iris, corner_a, corner_b, lid_top, lid_bottom):
    """Return (horizontal, vertical) iris position inside one eye.

    horizontal: 0 at corner_a, 1 at corner_b.
    vertical:   0 at the top lid, 1 at the bottom lid, or None while blinking.
    """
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
    eye_len = eye_len2 ** 0.5
    if lid_gap / eye_len < 0.12:  # eye almost closed (blink): vertical is unreliable
        return horizontal, None
    vertical = float((iris_p[1] - top[1]) / (bottom[1] - top[1]))
    return horizontal, vertical


def gaze_numbers(lm, w, h):
    """Return (gaze_x, gaze_y). Both are 0 when looking straight at the camera.

    gaze_y is None during a blink.
    """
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

    def __init__(self, seconds=0.6):
        self.seconds = seconds
        self.buf = deque()

    def update(self, t, value):
        self.buf.append((t, value))
        while self.buf and t - self.buf[0][0] > self.seconds:
            self.buf.popleft()
        if len(self.buf) < 3:  # slow cameras give few frames per window
            return 0.0
        return float(np.std([v for _, v in self.buf]))

    def reset(self):
        self.buf.clear()


def open_camera(index, backend="msmf", fmt="default"):
    """backend: dshow, msmf or auto.  fmt: MJPG, YUY2 or default.

    camera_check.py tells you which pair gives the most frames per second.
    """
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


def main():
    parser = argparse.ArgumentParser(description="Ellipsis step 1: live face numbers")
    parser.add_argument("--camera", type=int, default=0, help="camera number (try 1 if 0 is wrong)")
    parser.add_argument("--backend", choices=["dshow", "msmf", "auto"], default="msmf",
                        help="camera driver on Windows (msmf gave 30 fps on the owner's laptop, dshow 16)")
    parser.add_argument("--format", choices=["MJPG", "YUY2", "default"], default="default",
                        help="video format asked from the camera")
    parser.add_argument("--model", default=str(HERE / "face_landmarker.task"))
    parser.add_argument("--lip-threshold", type=float, default=0.005,
                        help="lip_motion above this counts as 'moving' "
                             "(set from your first run: closed mouth stayed under 0.003, talking was mostly 0.01 to 0.05)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print("\nThe face model file is missing:", model_path)
        print("Download it from this address, save it next to this script, then run again:")
        print(" ", MODEL_URL)
        return 1

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = open_camera(args.camera, args.backend, args.format)
    if not cap.isOpened():
        print("\nCould not open camera number", args.camera)
        print("Close other apps that use the camera (Zoom, Teams, Camera app) and try again,")
        print("or try:  python step1_face_numbers.py --camera 1")
        return 1

    log_path = HERE / "face_numbers_log.csv"
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["t_sec", "face_found", "mouth_open", "lip_motion", "gaze_x", "gaze_y", "head_turn", "ms"])

    lips = LipMotion(0.6)
    timings = []
    frame_times = []
    frames = faces_seen = 0
    t0 = time.monotonic()
    last_ts = -1
    last_print = t0

    print("Running. Press q or Esc in the video window to stop.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("The camera stopped giving frames.")
            break
        now = time.monotonic()
        frame_times.append(now)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((now - t0) * 1000)
        if ts <= last_ts:  # the model needs strictly increasing time stamps
            ts = last_ts + 1
        last_ts = ts

        started = time.perf_counter()
        result = landmarker.detect_for_video(mp_image, ts)
        ms = (time.perf_counter() - started) * 1000
        timings.append(ms)
        frames += 1

        view = cv2.flip(frame, 1)  # mirror so it feels like a mirror
        lines = []
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            faces_seen += 1
            mouth = mouth_open_ratio(lm, w, h)
            motion = lips.update(now, mouth)
            gx, gy = gaze_numbers(lm, w, h)
            turn = head_turn(lm, w, h)
            moving = motion > args.lip_threshold
            on_screen = abs(gx) < 0.35 and abs(turn) < 0.5

            lines = [
                (f"mouth_open {mouth:5.2f}", (0, 255, 0)),
                (f"lip_motion {motion:5.3f}  -> {'MOVING' if moving else 'still'}", (0, 255, 255) if moving else (0, 255, 0)),
                (f"gaze_x {gx:+5.2f}  gaze_y {('%+5.2f' % gy) if gy is not None else ' blink'}", (0, 255, 0)),
                (f"head_turn {turn:+5.2f}  -> {'on screen' if on_screen else 'AWAY'}", (0, 255, 0) if on_screen else (0, 165, 255)),
                (f"model {ms:5.1f} ms", (255, 255, 255)),
            ]
            for i in (UPPER_LIP_INNER, LOWER_LIP_INNER, R_IRIS_CENTER, L_IRIS_CENTER):
                x = int(w - lm[i].x * w)  # w minus x because the view is mirrored
                y = int(lm[i].y * h)
                cv2.circle(view, (x, y), 2, (0, 0, 255), -1)

            log.writerow([f"{now - t0:.3f}", 1, f"{mouth:.4f}", f"{motion:.4f}", f"{gx:.4f}",
                          "" if gy is None else f"{gy:.4f}", f"{turn:.4f}", f"{ms:.1f}"])
            if now - last_print >= 1.0:
                last_print = now
                print(f"mouth {mouth:4.2f} | lip_motion {motion:5.3f} | gaze_x {gx:+5.2f} | "
                      f"head_turn {turn:+5.2f} | {ms:4.1f} ms")
        else:
            lips.reset()
            lines = [("NO FACE FOUND", (0, 0, 255)), (f"model {ms:5.1f} ms", (255, 255, 255))]
            log.writerow([f"{now - t0:.3f}", 0, "", "", "", "", "", f"{ms:.1f}"])

        for n, (text, color) in enumerate(lines):
            cv2.putText(view, text, (10, 25 + 26 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        cv2.imshow("Ellipsis step 1 (q to quit)", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    log_file.close()

    print("\n----- Summary -----")
    print(f"frames: {frames}")
    if frames:
        print(f"face found in: {100 * faces_seen / frames:.0f}% of frames")
        arr = np.array(timings)
        p95 = float(np.percentile(arr, 95))
        print(f"face model time: average {arr.mean():.1f} ms, 95th percentile {p95:.1f} ms")
        print("Pass line for this step: 95th percentile under about 30 ms ->",
              "PASS" if p95 < 30 else "TOO SLOW (tell me the numbers)")
        if len(frame_times) > 2:
            gaps = np.diff(frame_times)
            fps = 1.0 / float(np.median(gaps))
            print(f"camera speed: about {fps:.0f} frames per second (typical gap between frames)")
            print("Camera line: at least 15 fps ->",
                  "OK" if fps >= 15 else "SLOW (try a brighter room or tell me the number)")
    print(f"numbers saved to: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
