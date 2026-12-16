# AirDraw AI

[![tests](https://github.com/malek660/airdraw-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/malek660/airdraw-ai/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Draw in the air with your finger in front of a plain webcam — then one gesture turns the doodle into a finished artwork with generative AI.

| Air sketch (webcam) | → AI watercolor | → Neon style |
|---|---|---|
| ![sketch](docs/sketch.png) | ![watercolor](docs/watercolor.png) | ![neon](docs/neon.png) |

No GPU, no stylus, no touchscreen: hand tracking runs on the CPU, image generation runs on a free Hugging Face Space.

## How it works

```
webcam → MediaPipe Hand Landmarker (21 points)
       → gesture classifier (draw / hover / rock sign / open palm)
       → One-Euro filter + stabilizer  → smooth neon strokes on a canvas
       → rock sign held 1 s → sketch exported → FLUX.1 Kontext (6 styles) → artwork
```

**Gestures**

| Gesture | Action |
|---|---|
| ☝️ index up | draw |
| ✌️ index + middle | hover: move, pick a colour or style |
| 🤘 rock sign held 1 s | AI transform |
| ✋ open palm held 1.2 s | clear the canvas |

Keys: `t` transform · `z` undo · `c` clear · `r` record · `s` save sketch · `1–6` style · `q` quit

Styles: watercolor, oil, 3D, photo, cyberpunk, anime.

## Bonus: Air Mouse

`air_mouse.py` controls the Windows cursor with your hand: pinch thumb + index to click or drag (write and draw in any app), pinch thumb + middle for right click, two fingers to scroll, `F8` pause, `F9` quit.

## Run it

```bash
pip install -r requirements.txt
# hand-tracking model (7.8 MB)
curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

python app.py          # AirDraw
python air_mouse.py    # Air Mouse (Windows)
python ai_art.py sketch.png watercolor out.png --subject "a house"   # AI only
```

Optional: set `HF_TOKEN` (free Hugging Face *Read* token) to avoid the anonymous daily GPU quota.

## Tests

```bash
python -m pytest -q     # 28 tests, no webcam needed
```

Gesture logic, smoothing and canvas are isolated from the camera, so they are tested on synthetic landmarks.

## Stack

Python · MediaPipe Tasks · OpenCV · NumPy · FLUX.1 Kontext (Hugging Face `gradio_client`) · pytest

## Author

**Malek Souayah** — AI engineer (LLM agents, computer vision) and international combat sports champion.
More: [AI Striking Coach](https://github.com/malek660/ai-striking-coach) — real-time boxing technique analysis from a webcam.

MIT License
