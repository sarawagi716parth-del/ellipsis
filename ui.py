"""Screen: the camera picture on the left, the conversation panel on the right.

The panel is drawn with Pillow so Hindi, Chinese and other scripts show
correctly (OpenCV on its own can only draw English letters).
"""

from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAVE_PIL = True
except Exception:  # pragma: no cover
    HAVE_PIL = False

VIEW_W, PANEL_W, H = 640, 520, 480

# Colours (red, green, blue) for the panel
WHITE, GRAY, DIM = (240, 240, 240), (150, 150, 155), (100, 100, 108)
DARK, CARD, LINE = (28, 28, 33), (44, 44, 52), (62, 62, 70)
BLUE, GREEN, ORANGE = (80, 155, 245), (90, 205, 115), (255, 165, 50)
YELLOW, RED, PURPLE = (245, 210, 60), (240, 85, 85), (185, 130, 255)

FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
             Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path("/System/Library/Fonts/Supplemental")]
FONT_FILES = {
    "latin": ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"],
    "indic": ["Nirmala.ttc", "Nirmala.ttf", "mangal.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"],
    "cjk": ["msyh.ttc", "msyh.ttf", "simsun.ttc", "YuGothM.ttc", "PingFang.ttc", "DejaVuSans.ttf"],
    "arabic": ["segoeui.ttf", "arial.ttf", "tahoma.ttf", "DejaVuSans.ttf"],
}


def _find_font(kind):
    for folder in FONT_DIRS:
        for name in FONT_FILES.get(kind, FONT_FILES["latin"]):
            path = folder / name
            if path.exists():
                return str(path)
    return None


def rgb_to_bgr(c):
    return (c[2], c[1], c[0])


class Painter:
    def __init__(self, script="latin"):
        self.ui_path = _find_font("latin")
        self.script_path = _find_font(script) or self.ui_path
        self._cache = {}

    def font(self, size, script=False):
        path = self.script_path if script else self.ui_path
        key = (path, size)
        if key not in self._cache:
            try:
                self._cache[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
            except Exception:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]


def _width(font, text):
    try:
        return font.getlength(text)
    except Exception:
        return 9 * len(text)


def wrap(text, font, width, max_lines):
    """Split text into lines that fit. Keeps the newest lines when there are too many."""
    text = (text or "").strip()
    if not text:
        return []
    spaced = " " in text
    words = text.split(" ") if spaced else list(text)
    sep = " " if spaced else ""
    lines, cur = [], ""
    for word in words:
        trial = cur + sep + word if cur else word
        if _width(font, trial) <= width:
            cur = trial
            continue
        if cur:
            lines.append(cur)
        cur = word
        while _width(font, cur) > width and len(cur) > 1:
            k = len(cur)
            while k > 1 and _width(font, cur[:k]) > width:
                k -= 1
            lines.append(cur[:k])
            cur = cur[k:]
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
        lines[0] = "\u2026" + lines[0]
    return lines


def _bar(d, x, y, w, h, frac, color):
    frac = min(max(frac, 0.0), 1.0)
    d.rectangle((x, y, x + w, y + h), fill=(70, 70, 78))
    if frac > 0:
        d.rectangle((x, y, x + int(w * frac), y + h), fill=color)


def draw_panel(p, info):
    if not HAVE_PIL:
        return _draw_panel_plain(info)
    img = Image.new("RGB", (PANEL_W, H), DARK)
    d = ImageDraw.Draw(img)
    d.text((16, 8), "ELLIPSIS", font=p.font(26), fill=WHITE)
    d.text((196, 17), info["lang_line"], font=p.font(15), fill=GRAY)

    text, color = info["status"]
    d.rounded_rectangle((12, 46, PANEL_W - 12, 90), radius=10, fill=CARD, outline=color, width=2)
    d.text((24, 54), text, font=p.font(22), fill=color)

    if info.get("progress") is not None:
        d.text((16, 98), info.get("progress_note", ""), font=p.font(15), fill=GRAY)
        _bar(d, 16, 122, PANEL_W - 32, 12, info["progress"], YELLOW)
    else:
        sil, pat = info["silence"], info["patience"]
        d.text((16, 96), f"Silence {sil:.1f} s      I wait up to {pat:.1f} s", font=p.font(15), fill=GRAY)
        _bar(d, 16, 118, PANEL_W - 32, 10, sil / max(pat, 0.1), GREEN)
        d.text((16, 134), "why: " + ", ".join(info["why"]), font=p.font(14), fill=GRAY)

    x = 16
    for label, key in (("looking away", "gaze_away"), ("head turned", "head_away"),
                       ("lips moving", "lips"), ("mouth open", "mouth_open")):
        on = bool(info["cues"].get(key, False))
        w = _width(p.font(14), label) + 16
        d.rounded_rectangle((x, 158, x + w, 180), radius=8, fill=(38, 96, 58) if on else CARD)
        d.text((x + 8, 161), label, font=p.font(14), fill=WHITE if on else DIM)
        x += w + 8

    d.line((16, 192, PANEL_W - 16, 192), fill=LINE)
    d.text((16, 198), "YOU", font=p.font(13), fill=BLUE)
    for i, line in enumerate(wrap(info["user_text"], p.font(18, True), PANEL_W - 32, 3)):
        d.text((16, 216 + i * 24), line, font=p.font(18, True), fill=WHITE)
    d.text((16, 292), "ELLIPSIS", font=p.font(13), fill=PURPLE)
    for i, line in enumerate(wrap(info["ai_text"], p.font(18, True), PANEL_W - 32, 4)):
        d.text((16, 310 + i * 24), line, font=p.font(18, True), fill=WHITE)

    d.line((16, 410, PANEL_W - 16, 410), fill=LINE)
    s = info["stats"]
    d.text((16, 416), f"Turns {s['turns']}     Interruptions avoided {s['avoided']}     Too-early replies {s['early']}",
           font=p.font(15), fill=WHITE)
    d.text((16, 437), f"Reply time {s['reply']}     Mode: {s['mode']}", font=p.font(15), fill=GRAY)
    d.text((16, 459), "q quit    r recalibrate    p plain 1-second timer on/off", font=p.font(13), fill=DIM)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _draw_panel_plain(info):
    panel = np.full((H, PANEL_W, 3), rgb_to_bgr(DARK), dtype=np.uint8)
    rows = [("ELLIPSIS  " + info["lang_line"], WHITE), (info["status"][0], info["status"][1]),
            (f"silence {info['silence']:.1f}s  waits {info['patience']:.1f}s", GRAY),
            ("You: " + (info["user_text"] or "")[-60:], WHITE), ("AI: " + (info["ai_text"] or "")[-60:], WHITE),
            (f"avoided {info['stats']['avoided']}  early {info['stats']['early']}", GRAY)]
    for i, (t, c) in enumerate(rows):
        cv2.putText(panel, t.encode("ascii", "replace").decode(), (12, 32 + 40 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, rgb_to_bgr(c), 1, cv2.LINE_AA)
    return panel


def draw_view(frame, info):
    if frame is None:
        view = np.full((H, VIEW_W, 3), 24, dtype=np.uint8)
        cv2.putText(view, info.get("camera_note", "Camera off: audio-only mode"), (40, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2, cv2.LINE_AA)
    else:
        view = cv2.resize(cv2.flip(frame, 1), (VIEW_W, H))
        if not info["face_ok"]:
            cv2.putText(view, "NO FACE FOUND", (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 230), 2, cv2.LINE_AA)
    cv2.rectangle(view, (0, 0), (VIEW_W - 1, H - 1), rgb_to_bgr(info["status"][1]), 8)
    banner = info.get("banner")
    if banner:
        text, color = banner
        cv2.rectangle(view, (8, 418), (VIEW_W - 9, 470), (20, 20, 20), -1)
        cv2.putText(view, text, (18, 451), cv2.FONT_HERSHEY_SIMPLEX, 0.56, rgb_to_bgr(color), 2, cv2.LINE_AA)
    return view
