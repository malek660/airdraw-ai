"""AirDraw AI - draw in the air with your finger, then let AI turn the doodle into art.

Gestures:  index up = draw | index+middle = hover (pick color/style, move)
           rock sign (index+pinky) held 1 s = AI transform | open palm held 1.2 s = clear
Keys:      t transform  z undo  c clear  r record  s save sketch  1-6 style  q/Esc quit
"""
from __future__ import annotations

import argparse
import os
import threading
import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import ai_art
from canvas import Canvas
from gestures import (DRAW, HOVER, INDEX_TIP, PALM, ROCK, HoldTimer, OneEuro, Pen,
                      Stabilizer, classify)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "hand_landmarker.task")
OUT = os.path.join(HERE, "outputs")

COLORS = [  # BGR neon palette
    (255, 80, 255), (255, 200, 0), (60, 255, 60), (0, 220, 255), (40, 40, 255), (255, 255, 255),
]
BAR_H = 70
FONT = cv2.FONT_HERSHEY_DUPLEX


def make_landmarker():
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    return vision.HandLandmarker.create_from_options(opts)


def open_camera(index, w, h):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def text(img, s, org, scale=0.7, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


class App:
    def __init__(self, args):
        self.args = args
        self.cap = open_camera(args.camera, args.width, args.height)
        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("Camera not available")
        self.h, self.w = frame.shape[:2]
        self.canvas = Canvas(self.w, self.h)
        self.lm = make_landmarker()
        self.stab = Stabilizer(3)
        self.pen = Pen(2, 6)
        self.filter = OneEuro()
        self.hold_ai = HoldTimer(1.0)
        self.hold_clear = HoldTimer(1.2)
        self.color = 0
        self.style = ai_art.STYLE_NAMES.index(args.style)
        self.thickness = 9
        # AI state
        self.busy = False
        self.error = None
        self.result = None          # BGR artwork
        self.result_t0 = 0.0
        self.sketch_img = None
        # recording
        self.writer = None
        os.makedirs(OUT, exist_ok=True)

    # ---- layout --------------------------------------------------------
    def color_slots(self):
        n, r = len(COLORS), 24
        return [((40 + i * 62, BAR_H // 2), r) for i in range(n)]

    def style_slots(self):
        slots, x = [], self.w - 20
        for name in reversed(ai_art.STYLE_NAMES):
            tw = cv2.getTextSize(name, FONT, 0.55, 1)[0][0] + 24
            x -= tw
            slots.insert(0, (name, (x, 14, x + tw, BAR_H - 14)))
            x -= 8
        return slots

    def hover_pick(self, p):
        for i, ((cx, cy), r) in enumerate(self.color_slots()):
            if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 <= (r + 6) ** 2:
                self.color = i
        for i, (_, (x0, y0, x1, y1)) in enumerate(self.style_slots()):
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                self.style = i

    # ---- AI ------------------------------------------------------------
    def start_transform(self):
        if self.busy or self.canvas.is_empty():
            return
        self.canvas.end()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        style = ai_art.STYLE_NAMES[self.style]
        sketch_path = os.path.join(OUT, f"{stamp}_sketch.png")
        art_path = os.path.join(OUT, f"{stamp}_{style}.png")
        self.sketch_img = self.canvas.export_sketch()
        cv2.imwrite(sketch_path, self.sketch_img)
        self.busy, self.error, self.result = True, None, None
        self.busy_t0 = time.monotonic()

        def work():
            try:
                ai_art.transform(sketch_path, style, art_path, self.args.subject)
                self.result = cv2.imread(art_path)
                self.result_t0 = time.monotonic()
                print("artwork:", art_path)
            except Exception as e:
                self.error = str(e)[:90]
                print("AI error:", e)
            finally:
                self.busy = False

        threading.Thread(target=work, daemon=True).start()

    # ---- drawing the UI ------------------------------------------------
    def draw_ui(self, img, gesture, pointer):
        bar = img[:BAR_H].copy()
        cv2.rectangle(bar, (0, 0), (self.w, BAR_H), (20, 20, 20), -1)
        cv2.addWeighted(bar, 0.6, img[:BAR_H], 0.4, 0, img[:BAR_H])
        for i, ((cx, cy), r) in enumerate(self.color_slots()):
            cv2.circle(img, (cx, cy), r, COLORS[i], -1, cv2.LINE_AA)
            if i == self.color:
                cv2.circle(img, (cx, cy), r + 5, (255, 255, 255), 2, cv2.LINE_AA)
        for i, (name, (x0, y0, x1, y1)) in enumerate(self.style_slots()):
            sel = i == self.style
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255) if sel else (90, 90, 90),
                          -1 if sel else 1, cv2.LINE_AA)
            cv2.putText(img, name, (x0 + 12, y1 - 13), FONT, 0.55,
                        (0, 0, 0) if sel else (230, 230, 230), 1, cv2.LINE_AA)

        if pointer is not None:
            col = COLORS[self.color]
            if gesture == DRAW:
                cv2.circle(img, pointer, self.thickness // 2 + 3, col, -1, cv2.LINE_AA)
            else:
                cv2.circle(img, pointer, 14, col, 2, cv2.LINE_AA)
            for timer, label in ((self.hold_ai, "AI"), (self.hold_clear, "CLEAR")):
                p = timer.progress()
                if p > 0:
                    cv2.ellipse(img, pointer, (34, 34), -90, 0, int(360 * p), (255, 255, 255), 4, cv2.LINE_AA)
                    text(img, label, (pointer[0] + 40, pointer[1] + 8), 0.7)

        y = self.h - 18
        text(img, "draw: 1 finger | pick: 2 fingers | AI: rock sign | clear: open palm", (16, y), 0.55,
             (200, 200, 200))
        if self.writer is not None:
            cv2.circle(img, (self.w - 30, BAR_H + 30), 10, (0, 0, 255), -1, cv2.LINE_AA)
            text(img, "REC", (self.w - 85, BAR_H + 38), 0.6, (0, 0, 255))
        if self.busy:
            t = time.monotonic() - self.busy_t0
            dots = "." * (int(t * 2) % 4)
            msg = f"AI is painting {ai_art.STYLE_NAMES[self.style]}{dots}  {t:4.0f}s"
            text(img, msg, (self.w // 2 - 220, self.h // 2), 1.0, (255, 230, 120), 2)
            cv2.ellipse(img, (self.w // 2, self.h // 2 + 60), (28, 28), int(t * 360) % 360, 0, 270,
                        (255, 230, 120), 4, cv2.LINE_AA)
        if self.error:
            text(img, "AI error: " + self.error, (16, BAR_H + 34), 0.6, (80, 80, 255))

    def draw_result(self, img):
        """Wipe reveal: sketch -> artwork, centred square."""
        side = min(self.h - BAR_H - 60, self.w // 2)
        x0, y0 = (self.w - side) // 2, BAR_H + 15
        art = cv2.resize(self.result, (side, side), interpolation=cv2.INTER_AREA)
        sk = cv2.resize(self.sketch_img, (side, side), interpolation=cv2.INTER_AREA)
        k = min(1.0, (time.monotonic() - self.result_t0) / 1.6)
        k = k * k * (3 - 2 * k)  # smoothstep
        cut = int(side * k)
        panel = sk.copy()
        panel[:, :cut] = art[:, :cut]
        if 0 < cut < side:
            cv2.line(panel, (cut, 0), (cut, side), (255, 255, 255), 3, cv2.LINE_AA)
        dim = img.copy()
        cv2.addWeighted(dim, 0.35, np.zeros_like(dim), 0.65, 0, img)
        img[y0:y0 + side, x0:x0 + side] = panel
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + side + 1, y0 + side + 1), (255, 255, 255), 2)
        # small sketch thumbnail
        th = side // 3
        img[y0:y0 + th, x0 - th - 20:x0 - 20] = cv2.resize(self.sketch_img, (th, th))
        text(img, "your doodle", (x0 - th - 20, y0 + th + 24), 0.55)

    # ---- main loop -----------------------------------------------------
    def toggle_record(self, fps):
        if self.writer is None:
            path = os.path.join(OUT, datetime.now().strftime("rec_%Y%m%d_%H%M%S.mp4"))
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.w, self.h))
            print("recording ->", path)
        else:
            self.writer.release()
            self.writer = None
            print("recording stopped")

    def run(self):
        cv2.namedWindow("AirDraw AI", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("AirDraw AI", self.w, self.h)
        t_start = time.monotonic()
        fps, last = 30.0, time.monotonic()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                           int((now - t_start) * 1000))
            gesture, pointer, pen_down = "none", None, False
            if res.hand_landmarks:
                lms = [(p.x, p.y) for p in res.hand_landmarks[0]]
                raw = classify(lms)
                gesture = self.stab.update(raw)
                pen_down = self.pen.update(raw == DRAW)
                tip = lms[INDEX_TIP]
                sx, sy = self.filter((tip[0] * self.w, tip[1] * self.h), now)
                pointer = (int(sx), int(sy))
            else:
                self.stab.update("none")
                self.filter.reset()
                self.pen.reset()

            showing_result = self.result is not None
            # gestures -> actions
            if self.hold_clear.update(gesture == PALM, now):
                self.canvas.clear()
                self.result, self.error = None, None
            if not showing_result and self.hold_ai.update(gesture == ROCK, now):
                self.start_transform()

            if not showing_result and not self.busy:
                if pen_down and pointer and pointer[1] > BAR_H:
                    if not self.canvas.drawing:
                        self.canvas.begin(COLORS[self.color], self.thickness)
                    self.canvas.add(pointer)
                else:
                    self.canvas.end()
                    if gesture == HOVER and pointer:
                        self.hover_pick(pointer)

            view = self.canvas.composite(frame)
            if showing_result:
                self.draw_result(view)
            self.draw_ui(view, gesture, pointer)
            if self.writer is not None:
                self.writer.write(view)
            cv2.imshow("AirDraw AI", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("t"):
                self.start_transform()
            elif key == ord("z"):
                self.canvas.undo()
            elif key == ord("c"):
                self.canvas.clear()
                self.result, self.error = None, None
            elif key == ord("r"):
                self.toggle_record(max(10, min(30, round(fps))))
            elif key == ord("s") and not self.canvas.is_empty():
                p = os.path.join(OUT, datetime.now().strftime("sketch_%Y%m%d_%H%M%S.png"))
                cv2.imwrite(p, self.canvas.export_sketch())
                print("saved", p)
            elif ord("1") <= key < ord("1") + len(ai_art.STYLE_NAMES):
                self.style = key - ord("1")

        if self.writer is not None:
            self.writer.release()
        self.cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--style", default="watercolor", choices=ai_art.STYLE_NAMES)
    ap.add_argument("--subject", help='what you draw, e.g. "a cat" (optional, helps the AI)')
    App(ap.parse_args()).run()


if __name__ == "__main__":
    main()
