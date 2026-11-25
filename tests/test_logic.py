import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import ai_art
from canvas import Canvas
from gestures import (DRAW, FIST, HOVER, NONE, PALM, ROCK, HoldTimer, OneEuro,
                      Stabilizer, classify)


def hand(up, angle=0.0):
    """Synthetic 21-point hand; up = [index, middle, ring, pinky]. angle rotates it."""
    lm = [(0.0, 0.0)] * 21
    lm[0] = (0.0, 0.0)
    for k, ext in enumerate(up):
        base = 5 + 4 * k            # mcp, pip, dip, tip
        x = -0.06 + 0.04 * k
        mcp = (x, -0.20)
        if ext:
            seg = [mcp, (x, -0.28), (x, -0.33), (x, -0.38)]
        else:
            seg = [mcp, (x, -0.26), (x, -0.22), (x, -0.18)]
        for j, p in enumerate(seg):
            lm[base + j] = p
    for j in range(1, 5):  # thumb, irrelevant
        lm[j] = (-0.1 - 0.02 * j, -0.1)
    c, s = math.cos(angle), math.sin(angle)
    return [(0.5 + x * c - y * s, 0.8 + x * s + y * c) for x, y in lm]


@pytest.mark.parametrize("up,expected", [
    ([1, 0, 0, 0], DRAW), ([1, 1, 0, 0], HOVER), ([1, 1, 1, 1], PALM),
    ([0, 0, 0, 0], FIST), ([1, 0, 0, 1], ROCK), ([0, 1, 1, 0], NONE),
])
@pytest.mark.parametrize("angle", [0.0, 0.6, -0.9])
def test_classify_rotation_invariant(up, expected, angle):
    assert classify(hand(up, angle)) == expected


def test_stabilizer_needs_consecutive_frames():
    s = Stabilizer(3)
    assert s.update(DRAW) == NONE
    assert s.update(DRAW) == NONE
    assert s.update(DRAW) == DRAW
    assert s.update(HOVER) == DRAW      # single glitch frame ignored
    assert s.update(DRAW) == DRAW


def test_hold_timer_fires_once():
    t = HoldTimer(1.0)
    assert not t.update(True, 0.0)
    assert 0.4 < t.progress(0.5) < 0.6
    assert t.update(True, 1.01)
    assert not t.update(True, 2.0)       # no re-fire while held
    assert not t.update(False, 2.1)
    assert not t.update(True, 2.2)


def test_one_euro_reduces_jitter():
    f = OneEuro()
    rng = np.random.default_rng(0)
    raw, out = [], []
    for i in range(200):
        p = (100 + rng.normal(0, 3), 100 + rng.normal(0, 3))
        raw.append(p)
        out.append(f(p, i / 30))
    assert np.std(np.array(out[50:]), axis=0).max() < np.std(np.array(raw[50:]), axis=0).max() / 2


def test_canvas_stroke_undo_clear():
    c = Canvas(200, 100)
    assert c.is_empty()
    c.begin((255, 0, 255), 4)
    for x in range(10, 120, 5):
        c.add((x, 50))
    c.end()
    assert not c.is_empty() and c.layer.any()
    c.begin((0, 255, 0), 4)
    c.end()                              # empty stroke discarded
    assert len(c.strokes) == 1
    c.undo()
    assert c.is_empty() and not c.layer.any()


def test_export_sketch_is_cropped_and_centered():
    c = Canvas(1280, 720)
    c.begin((255, 255, 255), 8)
    for x in range(900, 1000, 4):
        c.add((x, 600))
    c.end()
    img = c.export_sketch(256)
    assert img.shape == (256, 256, 3)
    ys, xs = np.where(img.min(axis=2) < 200)
    assert xs.min() < 60 and xs.max() > 196            # stroke spans the crop
    assert abs((ys.min() + ys.max()) / 2 - 128) < 10    # vertically centred


def test_prompt_keeps_composition():
    p = ai_art.build_prompt("watercolor", "a cat")
    assert "a cat" in p and "composition" in p
    with pytest.raises(ValueError):
        ai_art.build_prompt("nope")


from gestures import Pinch, map_to_screen, pinch_ratio


def test_pinch_hysteresis():
    p = Pinch(0.3, 0.45)
    assert not p.update(0.5)
    assert p.update(0.29)
    assert p.update(0.40)        # between thresholds: stays pressed (no flicker)
    assert not p.update(0.46)
    assert not p.update(0.35)    # between thresholds: stays released


def test_pinch_ratio_scale_invariant():
    near = hand([1, 0, 0, 0])
    far = [(0.5 + (x - 0.5) * 0.5, 0.8 + (y - 0.8) * 0.5) for x, y in near]
    assert abs(pinch_ratio(near) - pinch_ratio(far)) < 1e-9


def test_map_to_screen_clamps_and_scales():
    box, scr = (0.2, 0.2, 0.8, 0.8), (1920, 1080)
    assert map_to_screen((0.2, 0.2), box, scr) == (0, 0)
    assert map_to_screen((0.8, 0.8), box, scr) == (1919, 1079)
    assert map_to_screen((0.0, 1.0), box, scr) == (0, 1079)
    assert map_to_screen((0.5, 0.5), box, scr) == (959, 539)


from gestures import Pen


def test_pen_ignores_short_dropouts():
    p = Pen(2, 6)
    assert not p.update(True)
    assert p.update(True)                    # down after 2 frames
    for _ in range(5):
        assert p.update(False)               # 5 glitch frames: line not cut
    assert p.update(True)
    for _ in range(5):
        p.update(False)
    assert not p.update(False)               # 6th frame: pen lifted
