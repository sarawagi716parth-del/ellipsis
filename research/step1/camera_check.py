"""
Ellipsis - camera speed check

Tries your webcam in several ways (3 drivers x 3 video formats) for about
3 seconds each and prints how many frames per second each way really gives.
No window opens. Nothing is saved. Takes about 1 minute.

How to run (venv active, in C:\ellipsis):
    python camera_check.py
    python camera_check.py --camera 1      (if your laptop has more than one camera)

Close Zoom, Teams and the Camera app first.
"""

import argparse
import os
import sys
import time

# This setting makes the "MSMF" driver open much faster on Windows.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2


def fourcc_text(cap):
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    if code <= 0:
        return "?"
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip() or "?"


def measure(index, backend, fmt, seconds=3.0):
    try:
        cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
    except Exception as exc:  # some drivers raise instead of returning "not opened"
        return {"error": str(exc)}
    if not cap.isOpened():
        return {"error": "could not open"}
    if fmt:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    warm_end = time.monotonic() + 1.0  # first second is thrown away (camera wakes up)
    while time.monotonic() < warm_end:
        cap.read()

    frames = 0
    brightness = []
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        brightness.append(float(frame.mean()))
    elapsed = time.monotonic() - start
    result = {
        "fps": frames / elapsed if elapsed > 0 else 0.0,
        "bright": sum(brightness) / len(brightness) if brightness else 0.0,
        "reported": cap.get(cv2.CAP_PROP_FPS),
        "format": fourcc_text(cap),
        "size": f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
    }
    cap.release()
    return result


def main():
    parser = argparse.ArgumentParser(description="Ellipsis camera speed check")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    backends = [("auto", None)]
    if sys.platform.startswith("win"):
        backends = [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF), ("auto", None)]
    formats = [("default", None), ("MJPG", "MJPG"), ("YUY2", "YUY2")]

    print(f"Testing camera {args.camera}. Sit in front of it as you normally would.\n")
    print(f"{'driver':<7} {'format asked':<13} {'fps measured':>12} {'brightness':>11}  gets")
    best = None
    for b_name, b in backends:
        for f_name, f in formats:
            r = measure(args.camera, b, f)
            if "error" in r:
                print(f"{b_name:<7} {f_name:<13} {'-':>12} {'-':>11}  {r['error']}")
                continue
            print(f"{b_name:<7} {f_name:<13} {r['fps']:>12.1f} {r['bright']:>11.0f}  {r['format']} {r['size']}")
            if best is None or r["fps"] > best[0]:
                best = (r["fps"], b_name, f_name, r["bright"])

    print()
    if best is None:
        print("No way of opening the camera worked. Close other apps that use it and try --camera 1.")
        return 1
    fps, b_name, f_name, bright = best
    print(f"Fastest: driver {b_name}, format {f_name}, about {fps:.0f} frames per second.")
    if bright < 70:
        print(f"The picture is dark (brightness {bright:.0f} out of 255). Many webcams drop to about 7 fps")
        print("in dim light. Put a lamp or window in FRONT of you and run this again.")
    if fps < 15:
        print("Still under 15 fps. Send me this whole table.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
