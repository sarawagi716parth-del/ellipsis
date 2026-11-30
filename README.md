# Ellipsis

**An offline speaking partner that waits while you think.**

Millions of learners can read a language but freeze when they have to speak it. AI voice tutors should help, but they decide you have finished after about one second of silence. A learner who pauses to find a word gets cut off, and the AI talks over them.

Ellipsis watches your face through the webcam while you are silent:

| What the camera sees | What Ellipsis does |
|---|---|
| You look away or turn your head | You are thinking. It waits longer (up to 4 s). |
| Your lips are still moving or your mouth is open | You are mid-sentence. It waits a bit longer. |
| You look at the screen with your mouth closed | You are done. It answers quickly (0.7 s). |

Everything runs **on your laptop, offline**: no audio or video leaves the computer, nothing is saved, and there is no server cost. Pick a language pack, and the AI holds a spoken conversation with you in that language.

The screen counts **"Interruptions avoided"**: each time a normal 1-second timer would have cut you off but Ellipsis waited. Press **p** to switch to a plain 1-second timer and feel the difference.

**Demo video:** DEMO_VIDEO_LINK

## Two versions

| | Laptop app (`ellipsis.py`) | Web demo (`server.py` + `web/index.html`) |
|---|---|---|
| Who it is for | Learners: fully offline on their own laptop | Judges: try it from a link |
| Face tracking | On the laptop | In the browser (video never leaves it) |
| Speech to text, AI, voice | On the laptop | On the demo server |
| Run | `python ellipsis.py` | `python server.py`, open http://localhost:8000 |

How the live demo is hosted, and how to move it to Azure: see [DEPLOY.md](DEPLOY.md).

## How it works

```
 microphone ──► voice detector (Silero) ──┐
                                          ├──► Judge: "is this person finished?" ──► speech-to-text (Whisper)
 webcam ──► face points (MediaPipe) ──────┘          (turn.py)                              │
            mouth, lips, eyes, head                                                         ▼
                                                                 AI partner (Qwen3.5 2B via Ollama)
 speakers ◄── voice (Piper, one per language pack) ◄── sentence by sentence ◄────────────────┘
```

| Part | Tool | Size | Why |
|---|---|---|---|
| AI partner | Qwen3.5 2B, 4-bit, through Ollama | 1.9 GB | 201 languages, runs on an 8 GB RAM laptop, Apache 2.0 |
| Speech to text | faster-whisper `base` | about 145 MB | 99 languages, fast on a laptop CPU |
| Voice (language pack) | Piper voices | 20 to 75 MB each | fast offline voices for 20+ languages |
| Face | MediaPipe Face Landmarker | 4 MB | 478 face points, about 8 ms per frame |
| Voice detector | Silero VAD (pysilero-vad) | tiny | tells speech from silence every 32 ms |

## Language packs

English (US), English (UK), Hindi, Spanish, French, German, Italian, Portuguese (Brazil), Russian, Chinese (Mandarin), Arabic, Turkish, Ukrainian, Vietnamese, Polish, Dutch, Indonesian, Swahili, Nepali, Malayalam, Telugu.

A pack is the voice for that language. The speech recogniser and the AI are shared, so a new language costs one small download. Add a language by adding one line to `languages.json`.

## Install (Windows, Python 3.11)

1. Install [Ollama](https://ollama.com/download) and pull one model, for example `ollama pull qwen3.5:2b-q4_K_M` or `ollama pull gemma4:e2b-it-qat`. The app uses the best one already installed.
2. In this folder:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install fastapi uvicorn python-multipart     # only for the web demo
   ```
3. Run the laptop app: `python ellipsis.py`. Or the web demo: `python server.py`, then open http://localhost:8000

First run downloads the speech model (about 145 MB), the face model (4 MB) and your language pack. After that it works with no internet.

Useful options: `--lang hi` (skip the menu), `--level intermediate`, `--asr small` (more accurate speech recognition, slower), `--no-camera` (audio only), `--list-mics` and `--mic N`.

## Keys

`q` quit, `r` recalibrate the face, `p` switch between Ellipsis and a plain 1-second timer.

## Tests

```
python tests/test_logic.py    # turn-taking logic, text handling, packs, AI streaming (fake Ollama)
python tests/smoke_test.py    # the whole app for 13 s with a fake camera, mic and AI
```

## Honest limits

- The waiting rules (0.7 s base, +2.5 s looking away, +1.0 s lips moving) are first values from tests on one face. They need tuning with more speakers.
- While Ellipsis is speaking it does not listen (this stops it hearing its own voice through the speakers).
- Speech recognition with the small `base` model is weaker for Indian languages than for English. `--asr small` helps.
- It is a laptop app, not a website, because the whole point is that it runs offline on your own computer.

## Privacy

No audio, video or transcript is written to disk or sent anywhere. The only internet use is the one-time download of models and voices.

Built for the Build for Bharat hackathon (Scaler x Wispr Flow).
