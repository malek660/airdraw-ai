"""Pure gesture logic (no camera, no MediaPipe) so it can be unit-tested.

Landmarks follow the MediaPipe hand model: 21 points, (x, y) normalised.
"""
from __future__ import annotations

import math
import time

WRIST = 0
# (tip, pip) pairs for index, middle, ring, pinky
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))
INDEX_TIP = 8

NONE, DRAW, HOVER, PALM, FIST, ROCK = "none", "draw", "hover", "palm", "fist", "rock"


def _d(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fingers_up(lm, ratio: float = 1.1) -> list[bool]:
    """[index, middle, ring, pinky] extended?  Rotation-invariant:
    a finger is extended when its tip is clearly farther from the wrist
    than its PIP joint."""
    w = lm[WRIST]
    return [_d(lm[tip], w) > _d(lm[pip], w) * ratio for tip, pip in FINGERS]


def classify(lm) -> str:
    i, m, r, p = fingers_up(lm)
    if i and not m and not r and not p:
        return DRAW
    if i and m and not r and not p:
        return HOVER
    if i and m and r and p:
        return PALM
    if i and p and not m and not r:
        return ROCK
    if not (i or m or r or p):
        return FIST
    return NONE


THUMB_TIP, MIDDLE_TIP, MIDDLE_MCP = 4, 12, 9


def hand_scale(lm) -> float:
    """Wrist -> middle-finger knuckle: stable size reference, whatever the distance to the camera."""
    return max(_d(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def pinch_ratio(lm, a: int = THUMB_TIP, b: int = INDEX_TIP) -> float:
    return _d(lm[a], lm[b]) / hand_scale(lm)


class Pinch:
    """Pinch detector with hysteresis (no flicker around the threshold)."""

    def __init__(self, on: float = 0.30, off: float = 0.45):
        self.on, self.off = on, off
        self.down = False

    def update(self, ratio: float) -> bool:
        if self.down and ratio > self.off:
            self.down = False
        elif not self.down and ratio < self.on:
            self.down = True
        return self.down


def map_to_screen(p, box, screen):
    """Map a normalised point inside `box` (x0, y0, x1, y1) of the camera image to
    screen pixels. Using a box smaller than the frame lets you reach the screen
    corners without your hand leaving the camera view."""
    x0, y0, x1, y1 = box
    u = min(1.0, max(0.0, (p[0] - x0) / (x1 - x0)))
    v = min(1.0, max(0.0, (p[1] - y0) / (y1 - y0)))
    return int(u * (screen[0] - 1)), int(v * (screen[1] - 1))


class Stabilizer:
    """Only switch to a new gesture after it was seen `frames` times in a row."""

    def __init__(self, frames: int = 3):
        self.frames = frames
        self.current = NONE
        self._cand = NONE
        self._count = 0

    def update(self, g: str) -> str:
        if g == self.current:
            self._cand, self._count = g, 0
            return self.current
        if g == self._cand:
            self._count += 1
        else:
            self._cand, self._count = g, 1
        if self._count >= self.frames:
            self.current, self._count = g, 0
        return self.current


class Pen:
    """Asymmetric hysteresis for the pen: goes down fast, lifts only after the
    'draw' pose has been gone for `off_frames` frames -> letters are not cut."""

    def __init__(self, on_frames: int = 2, off_frames: int = 6):
        self.on_frames, self.off_frames = on_frames, off_frames
        self.down = False
        self._n = 0

    def update(self, drawing: bool) -> bool:
        if drawing != self.down:
            self._n += 1
            if self._n >= (self.on_frames if drawing else self.off_frames):
                self.down, self._n = drawing, 0
        else:
            self._n = 0
        return self.down

    def reset(self):
        self.down, self._n = False, 0


class HoldTimer:
    """Fires once when a gesture is held for `seconds`. progress() in [0, 1]."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self._start: float | None = None
        self._fired = False

    def update(self, active: bool, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if not active:
            self._start, self._fired = None, False
            return False
        if self._start is None:
            self._start = now
        if not self._fired and now - self._start >= self.seconds:
            self._fired = True
            return True
        return False

    def progress(self, now: float | None = None) -> float:
        if self._start is None or self._fired:
            return 0.0
        now = time.monotonic() if now is None else now
        return min(1.0, (now - self._start) / self.seconds)


class OneEuro:
    """One-Euro filter (Casiez 2012): smooth when slow, responsive when fast."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: tuple[float, float], t: float) -> tuple[float, float]:
        if self._x is None:
            self._x, self._dx, self._t = x, (0.0, 0.0), t
            return x
        dt = max(t - self._t, 1e-3)
        self._t = t
        dx = tuple((x[k] - self._x[k]) / dt for k in range(2))
        ad = self._alpha(self.d_cutoff, dt)
        self._dx = tuple(ad * dx[k] + (1 - ad) * self._dx[k] for k in range(2))
        speed = math.hypot(*self._dx)
        a = self._alpha(self.min_cutoff + self.beta * speed, dt)
        self._x = tuple(a * x[k] + (1 - a) * self._x[k] for k in range(2))
        return self._x
