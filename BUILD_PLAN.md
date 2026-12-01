# Ellipsis: build plan and build log (30 Nov 2026)

Renamed from Baatcheet to Ellipsis on 30 Nov 2026 (the "..." of a pause that does not mean you are done).

Built in one sitting for the Build for Bharat hackathon (Scaler x Wispr Flow), Round 2. Goal: a working offline conversation-practice app on a Windows laptop, any language, AI model that fits in 8 GB RAM.

## 1. Decisions

| Question | Decision | Reason |
|---|---|---|
| Who builds it | Claude, one agent, in one pass | The app is one tightly coupled real-time loop. Parallel agents (a "swarm") tend to break at the joins, and the real bottleneck is testing on the laptop, which no cloud agent can do. Step 1 and Step 2 code (face numbers, turn logic) already existed and were reused. |
| Platform | Windows laptop, Python 3.11 | Same machine and venv where Step 1 passed (face found 100%, 8 ms per frame, camera about 25 to 30 fps with the msmf driver). Phones are out of scope for now. |
| AI model | `qwen3.5:2b-q4_K_M` through Ollama (1.9 GB) | Qwen3.5 Small (0.8B, 2B, 4B, 9B) released 2 Mar 2026. 2B scores 55.3 on MMLU-Pro (non-thinking) against 40.2 for Qwen3-1.7B and 29.7 for Qwen3.5-0.8B. Ollama lists 201 languages and dialects. Fits 8 GB RAM. |
| Rejected: Gemma 4 E2B | Too big through Ollama | `gemma4:e2b` on Ollama is a 7.2 GB download (5.12B parameters with vision and audio parts). Too heavy for an 8 GB laptop through Ollama. |
| Rejected: sub-1B models | Too weak | Qwen3.5-0.8B is fast but much weaker (29.7 MMLU-Pro). Can be tried with `--model qwen3.5:0.8b` on very weak laptops. |
| Model runner | Ollama | One Windows installer, no compiling. `llama-cpp-python` has no Windows wheels on PyPI (would need a C++ build). The app talks to Ollama with the Python standard library only. |
| Speech to text | faster-whisper `base`, int8, CPU | 99 languages, one model for all packs. Windows wheels exist for all its parts on Python 3.11 (ctranslate2, tokenizers abi3, onnxruntime, av 18.x). |
| Voice | Piper (`piper-tts` 1.8.0) | Windows wheel (cp39-abi3). One voice file per language = the "language pack". Voice is picked from Piper's own catalogue (voices.json) at download time, best quality first. |
| Face | MediaPipe Face Landmarker | Already working on the laptop (Step 1). |
| Voice detector | Silero via `pysilero-vad` | Already chosen in Step 2. 32 ms steps. |
| Screen text | Pillow | OpenCV cannot draw Hindi or Chinese. Pillow with Nirmala UI (Indic) or Microsoft YaHei (Chinese) fonts can. |
| Thinking mode | Off (`think: false`) | Saves seconds per reply. If a model has no thinking switch, the app retries without it. |

## 2. How a turn works

1. Calibration: 3 seconds looking at the screen, mouth closed, quiet. Sets this person's own baseline (Step 1 showed fixed thresholds break when you sit differently).
2. The learner speaks. Every 32 ms the voice detector says speech or silence. Half a second of audio before the first word is kept so the first word is not cut.
3. During silence, the Judge sets how long to wait: 0.7 s base, +2.5 s if looking away or head turned, +1.0 s if lips still moving, +0.6 s if mouth open, never more than 4 s. With no face it acts like a 1 s timer.
4. If the learner speaks again after more than 1 s of silence, that is counted as an "interruption avoided" (a normal timer would have cut in).
5. When the wait runs out, the audio goes to Whisper, the text goes to the AI, and the AI's answer is spoken sentence by sentence (the voice starts on sentence one while the AI writes sentence two).
6. If the learner starts talking again before the voice starts, the answer is dropped and Ellipsis keeps listening ("too-early reply" counter).
7. While the AI speaks, the microphone is ignored, so it does not hear itself.
8. Only exchanges that were actually spoken are kept in the conversation memory (last 12 messages).

## 3. Files

| File | What it does |
|---|---|
| `ellipsis.py` | Start-up menus, the main camera and microphone loop, the conversation threads |
| `turn.py` | Judge logic (from Step 2, tested): baseline, cues, patience, TurnJudge |
| `face.py` | Face numbers (from Step 1), camera opening, face model download |
| `speech.py` | Microphone, Whisper, Piper, playback, sentence splitter, text cleaning |
| `brain.py` | Ollama client: check, pull, load, streaming chat |
| `packs.py` | Language pack menu, catalogue lookup, download |
| `languages.json` | The 21 language packs |
| `ui.py` | Screen drawing |
| `tests/test_logic.py` | 11 logic tests, including a fake Ollama server |
| `tests/smoke_test.py` | Runs the whole app with fake camera, mic, speakers and AI |

## 4. Test results (cloud workspace, 30 Nov 2026)

- `tests/test_logic.py`: 11 of 11 pass. Includes: hesitant pause while looking away is not cut off and counts 1 avoided interruption; clean finish answers at about 0.7 s; a 0.1 s cough is ignored; no face behaves like a 1 s timer; Hindi danda and Chinese full stops split correctly; Ollama streaming parsed, including the retry without `think`.
- `tests/smoke_test.py`: passes. 13 s run, 379 frames drawn at 1160 x 480. Calibration, greeting, a turn with a 2.2 s look-away pause, exactly one answer with the whole 4.9 s of speech, 1 interruption avoided, 0 too-early replies.
- Not tested in the cloud (no camera, microphone or Hugging Face access there): real Whisper, real Piper voices, real Ollama, real webcam. These are tested on the laptop.

## 5. On the laptop (to fill in after the first real run)

| Check | Result |
|---|---|
| App starts, pack downloads | |
| Calibration completes | |
| Greeting is spoken | |
| Reply time (end of turn to voice) | |
| Interruptions avoided in a 3-minute talk | |
| Hindi pack works | |

## 6. Known limits and next steps

- Waiting rules are first values from one face. Tune with 3+ speakers (master plan, Phase 0).
- No barge-in while the AI speaks (needs echo cancellation or headphones).
- Whisper `base` is weak on Indian languages; `small` is better but slower. A bake-off is planned (master plan, Phase 1).
- Round 2 asks for a "live link" and a Docker template. This is an offline laptop app, so the link is the GitHub repository plus the demo video.

## Sources

- Qwen3.5 Small release (0.8B, 2B, 4B, 9B, 2 Mar 2026): https://gigazine.net/gsc_news/en/20260303-qwen-3-5-small
- Ollama `qwen3.5:2b-q4_K_M` (1.9 GB) and 201 languages: https://ollama.com/library/qwen3.5:2b-q4_K_M , https://ollama.com/library/qwen3.5:2b-nvfp4
- Qwen3.5 small benchmarks (MMLU-Pro non-thinking): https://huggingface.co/zahuynh992/Qwen3.5-0.8B
- Ollama `gemma4:e2b` (7.2 GB): https://www.ollama.com/library/gemma4:e2b
- Gemini 3.8 Flash model card: https://deepmind.google/models/model-cards/gemini-3-8-flash/
- Piper voices: https://huggingface.co/rhasspy/piper-voices
- PyPI wheel checks (piper-tts 1.8.0, faster-whisper 1.2.1, ctranslate2 4.9.1, onnxruntime 1.32.0, av 18.1.1, llama-cpp-python 0.3.38): pypi.org JSON API, 30 Nov 2026

## 1 Dec 2026: one main folder and an Azure deploy script

- Folder layout: everything now lives in `C:\ellipsis` (the old `C:\baatcheet` working folder is retired). The repository root is `C:\ellipsis`; the Step 1 experiment files moved to `research/step1/`.
- Correction: Azure-side image builds (ACR Tasks, used by `az containerapp up --source`) are blocked on Azure for Students. The image is now built locally with Docker and pushed to a Basic registry.
- Added `deploy/azure.ps1` (build, deploy, update, demo-on, demo-off, url, delete) and rewrote `DEPLOY.md`.
- Cost plan: Container Apps scales to zero (free grant covers about 12.5 hours a month at 4 vCPU / 8 GiB), registry about 5 dollars a month, a 15 dollar budget alert.
- Not done yet: the web version and the Docker image have not been run end to end. `.\deploy\azure.ps1 build` is that first real test.
