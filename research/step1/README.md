# Step 1: face numbers on a real webcam (3 Oct 2026)

The first experiment behind Ellipsis: can a laptop webcam tell talking, thinking and looking away apart?

- `step1_face_numbers.py`: shows live mouth, lip-motion, gaze and head-turn numbers and saves them to a CSV.
- `camera_check.py`: finds the fastest camera driver and format on Windows.
- `face_numbers_log.csv`: numbers from a real run (no pictures, numbers only).

Results on the owner's Windows laptop (Python 3.11):
- Face found in 100% of frames; face model about 8 ms per frame (9.0 ms at the 95th percentile).
- Camera about 25 frames per second with the `msmf` driver (the `dshow` driver gave about 16).
- Each signal separated its cases: lip motion (silent vs talking), mouth opening, gaze (eyes aside), head turn (facing vs turned).
- Resting values shift between sessions, so the app calibrates for 3 seconds at the start instead of using fixed numbers.

Run (with the project's venv active, from this folder):
```
python step1_face_numbers.py --model ..\..\face_landmarker.task
```
