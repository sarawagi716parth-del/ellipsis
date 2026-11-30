"""Language packs.

A language pack is the voice for that language (a Piper voice, about 20 to 75 MB).
The speech recogniser (Whisper) and the AI model (Qwen3.5) are shared by every
language, so adding a language only downloads its voice.

The list of languages lives in languages.json. The exact voice file is looked up
in Piper's official voice catalogue (voices.json on Hugging Face) at download
time, so the best available quality is chosen automatically.
"""

import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKS_DIR = HERE / "packs"
HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
CATALOG_URL = HF_BASE + "voices.json?download=true"
QUALITY_ORDER = ["medium", "high", "low", "x_low"]


def load_languages():
    data = json.loads((HERE / "languages.json").read_text(encoding="utf-8"))
    return data["languages"]


def installed_voice(lang):
    """Path of a downloaded voice for this language, or None."""
    if not PACKS_DIR.exists():
        return None
    for prefix in lang["voices"]:
        for onnx in sorted(PACKS_DIR.glob(prefix + "*.onnx")):
            if onnx.with_suffix(".onnx.json").exists() and onnx.stat().st_size > 1_000_000:
                return onnx
    return None


def fetch_catalog():
    PACKS_DIR.mkdir(parents=True, exist_ok=True)
    cache = PACKS_DIR / "voices.json"
    try:
        with urllib.request.urlopen(CATALOG_URL, timeout=30) as r:
            raw = r.read()
        cache.write_bytes(raw)
    except Exception:
        if not cache.exists():
            raise
        raw = cache.read_bytes()
    return json.loads(raw)


def pick_voice(catalog, lang):
    """First voice that matches the language's preferred names, best quality first."""
    def quality_rank(key):
        q = catalog[key].get("quality")
        return QUALITY_ORDER.index(q) if q in QUALITY_ORDER else len(QUALITY_ORDER)

    for prefix in lang["voices"]:
        matches = [k for k in catalog if k.startswith(prefix)]
        if matches:
            return sorted(matches, key=lambda k: (quality_rank(k), k))[0]
    return None


def _download(url, dest, size=0):
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = size or int(r.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while True:
            block = r.read(1 << 16)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total:
                pct = int(100 * done / total)
                if pct // 5 != shown:
                    shown = pct // 5
                    sys.stdout.write(f"\r  {done / 1e6:5.1f} of {total / 1e6:.1f} MB ({pct}%)")
                    sys.stdout.flush()
    if total:
        print()
    tmp.replace(dest)


def download_pack(lang):
    print(f"\nFinding the {lang['name']} voice in the Piper catalogue...")
    catalog = fetch_catalog()
    key = pick_voice(catalog, lang)
    if key is None:
        raise RuntimeError(f"No Piper voice found for {lang['name']}")
    files = catalog[key]["files"]
    onnx_rel = next(p for p in files if p.endswith(".onnx"))
    json_rel = next(p for p in files if p.endswith(".onnx.json"))
    size = files[onnx_rel].get("size_bytes", 0)
    print(f"Downloading the {lang['name']} pack: voice '{key}' ({size / 1e6:.0f} MB)")
    PACKS_DIR.mkdir(parents=True, exist_ok=True)
    _download(HF_BASE + json_rel, PACKS_DIR / f"{key}.onnx.json")
    _download(HF_BASE + onnx_rel, PACKS_DIR / f"{key}.onnx", size)
    print("Done.")
    return PACKS_DIR / f"{key}.onnx"


def find_language(langs, wanted):
    wanted = wanted.strip().lower()
    for lang in langs:
        if wanted in (lang["id"].lower(), lang["name"].lower(), lang["whisper"].lower()):
            return lang
    return None


def choose_language(langs, preset=None):
    if preset:
        lang = find_language(langs, preset)
        if lang:
            return lang
        print(f"Unknown language '{preset}'. Pick one from the list.")
    print("\nLanguage packs (the voice downloads once, then everything works offline):\n")
    for i, lang in enumerate(langs, 1):
        state = "ready" if installed_voice(lang) else "download"
        print(f"  {i:2d}. {lang['name']:<22} {state}")
    while True:
        answer = input("\nType a number and press Enter: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(langs):
            return langs[int(answer) - 1]
        lang = find_language(langs, answer) if answer else None
        if lang:
            return lang
        print("Please type one of the numbers above.")
