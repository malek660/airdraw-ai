"""Neon drawing canvas: strokes, undo, glow rendering and clean sketch export."""
from __future__ import annotations

import cv2
import numpy as np


class Canvas:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.strokes: list[dict] = []
        self._current: dict | None = None
        self.layer = np.zeros((h, w, 3), np.uint8)

    # ---- editing -------------------------------------------------------
    def begin(self, color, thickness: int = 8):
        self._current = {"color": tuple(int(c) for c in color), "t": thickness, "pts": []}
        self.strokes.append(self._current)

    def add(self, pt, min_step: float = 2.0):
        if self._current is None:
            return
        pt = (int(pt[0]), int(pt[1]))
        pts = self._current["pts"]
        if pts and np.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) < min_step:
            return
        prev = pts[-1] if pts else pt
        pts.append(pt)
        cv2.line(self.layer, prev, pt, self._current["color"], self._current["t"], cv2.LINE_AA)

    def end(self):
        if self._current is not None and not self._current["pts"]:
            self.strokes.remove(self._current)
        self._current = None

    @property
    def drawing(self) -> bool:
        return self._current is not None

    def undo(self):
        self.end()
        if self.strokes:
            self.strokes.pop()
            self._redraw()

    def clear(self):
        self._current = None
        self.strokes.clear()
        self.layer[:] = 0

    def is_empty(self) -> bool:
        return not any(s["pts"] for s in self.strokes)

    def _redraw(self):
        self.layer[:] = 0
        for s in self.strokes:
            self._paint(self.layer, s, s["color"], s["t"])

    @staticmethod
    def _paint(img, s, color, t, scale=1.0, offset=(0, 0)):
        pts = [(int((x - offset[0]) * scale), int((y - offset[1]) * scale)) for x, y in s["pts"]]
        if len(pts) == 1:
            cv2.circle(img, pts[0], max(1, t // 2), color, -1, cv2.LINE_AA)
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, color, t, cv2.LINE_AA)

    # ---- rendering -----------------------------------------------------
    def composite(self, frame: np.ndarray) -> np.ndarray:
        """Neon glow over the camera frame."""
        if self.is_empty():
            return frame
        glow = cv2.GaussianBlur(self.layer, (0, 0), 9)
        out = cv2.add(frame, cv2.convertScaleAbs(glow, alpha=1.8))
        mask = self.layer.max(axis=2) > 0
        core = cv2.addWeighted(self.layer, 0.55, np.full_like(self.layer, 255), 0.45, 0)
        out[mask] = core[mask]
        return out

    def bbox(self):
        pts = np.array([p for s in self.strokes for p in s["pts"]])
        if len(pts) == 0:
            return None
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return int(x0), int(y0), int(x1), int(y1)

    def export_sketch(self, size: int = 1024, margin: float = 0.12) -> np.ndarray:
        """Clean square sketch (dark lines on white), cropped around the drawing."""
        img = np.full((size, size, 3), 255, np.uint8)
        box = self.bbox()
        if box is None:
            return img
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0, 40)
        side_m = side * (1 + 2 * margin)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        offset = (cx - side_m / 2, cy - side_m / 2)
        scale = size / side_m
        for s in self.strokes:
            dark = tuple(int(c * 0.7) for c in s["color"])
            t = max(3, int(s["t"] * scale * 0.8))
            self._paint(img, s, dark, t, scale, offset)
        return img
