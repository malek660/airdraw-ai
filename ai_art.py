"""Sketch -> artwork with FLUX.1 Kontext on a free Hugging Face ZeroGPU Space.

CLI:  python ai_art.py sketch.png watercolor out.png [--subject "a cat"]
Set HF_TOKEN (free Read token) to avoid the anonymous daily quota.
"""
from __future__ import annotations

import argparse
import os
import shutil

SPACE = "black-forest-labs/FLUX.1-Kontext-Dev"

STYLES = {
    "watercolor": "a delicate, detailed watercolor painting on textured paper, soft color washes",
    "oil": "a rich impressionist oil painting with thick visible brush strokes and vibrant colors",
    "3d": "a polished 3D animated movie render, soft global illumination, cute and expressive",
    "photo": "a photorealistic photograph, natural lighting, sharp focus, high detail",
    "cyberpunk": "a glowing neon cyberpunk digital artwork, night city lights, cinematic",
    "anime": "a hand-painted anime film illustration, lush colors, dreamy atmosphere",
}
STYLE_NAMES = list(STYLES)


def build_prompt(style: str, subject: str | None = None) -> str:
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}, choose from {STYLE_NAMES}")
    what = f"this rough hand-drawn sketch of {subject}" if subject else "this rough hand-drawn sketch"
    return (
        f"Transform {what} into {STYLES[style]}. "
        "Keep exactly the same composition, shapes, proportions and placement of every element. "
        "Interpret the doodle generously as a finished artwork; fill the whole background. "
        "No text, no lines of the sketch left visible."
    )


def transform(sketch_path: str, style: str, out_path: str, subject: str | None = None,
              seed: int = 0, token: str | None = None) -> str:
    from gradio_client import Client, handle_file

    token = token or os.environ.get("HF_TOKEN") or None
    client = Client(SPACE, token=token) if token else Client(SPACE)
    try:
        r = client.predict(handle_file(sketch_path), build_prompt(style, subject),
                           seed, seed == 0, 2.5, 28, api_name="/infer")
    except Exception as e:  # make the common failure readable
        msg = str(e)
        if "quota" in msg.lower():
            raise RuntimeError("ZeroGPU quota exceeded -> set HF_TOKEN (free Hugging Face token)") from e
        raise
    src = r[0]["path"] if isinstance(r[0], dict) else r[0]
    shutil.copy(src, out_path)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sketch")
    ap.add_argument("style", choices=STYLE_NAMES)
    ap.add_argument("out")
    ap.add_argument("--subject")
    a = ap.parse_args()
    print("ok", transform(a.sketch, a.style, a.out, a.subject))
