"""Air Mouse - control the Windows cursor with your hand through the webcam.

  move                   : the point between thumb and index follows your hand
  pinch thumb+index      : left click  (keep pinched and move = drag -> draw / write)
  pinch thumb+middle     : right click
  2 fingers (V) up/down  : scroll
  F8 pause/resume   F9 or q (preview window) quit
"""
from __future__ import annotations

import argparse
import ctypes
import os
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gestures import (DRAW, HOVER, INDEX_TIP, MIDDLE_TIP, THUMB_TIP, OneEuro, Pen, Pinch, Stabilizer,
                      classify, map_to_screen, pinch_ratio)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "hand_landmarker.task")

user32 = ctypes.windll.user32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)   # real pixels on scaled screens
except Exception:
    user32.SetProcessDPIAware()

LDOWN, LUP, RDOWN, RUP, WHEEL = 0x2, 0x4, 0x8, 0x10, 0x800
VK_F8, VK_F9 = 0x77, 0x78
LOST_GRACE = 0.35   # s: a short tracking dropout does not release the button


class Mouse:
    def __init__(self):
        self.left = False

    def move(self, x, y):
        user32.SetCursorPos(int(x), int(y))

    def left_down(self):
        if not self.left:
            user32.mouse_event(LDOWN, 0, 0, 0, 0)
            self.left = True

    def left_up(self):
        if self.left:
            user32.mouse_event(LUP, 0, 0, 0, 0)
            self.left = False

    def right_click(self):
        user32.mouse_event(RDOWN, 0, 0, 0, 0)
        user32.mouse_event(RUP, 0, 0, 0, 0)

    def scroll(self, ticks):
        user32.mouse_event(WHEEL, 0, 0, ctypes.c_ulong(int(120 * ticks) & 0xFFFFFFFF).value, 0)


_keys_down: dict[int, bool] = {}


def key_pressed(vk) -> bool:
    """True once when the key goes down (ignores presses made before the program started)."""
    down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
    was = _keys_down.get(vk, True)          # first call: assume held -> no false trigger
    _keys_down[vk] = down
    return down and not was


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--pinch-on", type=float, default=0.30, help="lower = must pinch harder")
    ap.add_argument("--pinch-off", type=float, default=0.45)
    ap.add_argument("--smooth", type=float, default=1.5, help="lower = smoother, more lag")
    ap.add_argument("--mode", choices=["finger", "pinch"], default="finger",
                    help="finger: index alone = pen down (easy, fast) | pinch: thumb+index = click")
    ap.add_argument("--speed", type=float, default=1.0,
                    help=">1 = less hand movement for the whole screen")
    a = ap.parse_args()

    screen = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
    # active zone in the camera image (kept away from the edges, where tracking is lost)
    cx, cy, hw, hh = 0.5, 0.45, 0.30 / a.speed, 0.25 / a.speed
    box = (cx - hw, cy - hh, cx + hw, cy + hh)
    lm_model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.45, min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35))

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    mouse, filt = Mouse(), OneEuro(min_cutoff=a.smooth, beta=0.01)
    left, right = Pinch(a.pinch_on, a.pinch_off), Pinch(a.pinch_on, a.pinch_off)
    stab = Stabilizer(2)
    pen = Pen(2, 6)
    enabled, scroll_y, last_seen, last_state = True, None, 0.0, None
    t0 = time.monotonic()
    win = "Air Mouse"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 400, 300)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    print(f"screen {screen[0]}x{screen[1]} - F8 pause, F9 quit", flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.monotonic()
        res = lm_model.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
            int((now - t0) * 1000))

        if key_pressed(VK_F8):
            enabled = not enabled
            mouse.left_up()
        if key_pressed(VK_F9):
            break

        ratio = None
        if res.hand_landmarks:
            last_seen = now
            lm = [(p.x, p.y) for p in res.hand_landmarks[0]]
            raw = classify(lm)
            gesture = stab.update(raw)
            ratio = pinch_ratio(lm, THUMB_TIP, INDEX_TIP)
            pin_l = left.update(ratio)
            was_r = right.down
            pin_r = right.update(pinch_ratio(lm, THUMB_TIP, MIDDLE_TIP)) and not pin_l

            if a.mode == "finger":
                # index alone = pen down ; open hand = pen up. Pointer = index tip.
                pin_l = pen.update(raw == DRAW)
                pin_r = False          # thumb touches folded middle finger -> no right click here
                px, py = lm[INDEX_TIP]
            else:
                # pointer = midpoint thumb/index: barely moves when you pinch
                px = (lm[THUMB_TIP][0] + lm[INDEX_TIP][0]) / 2
                py = (lm[THUMB_TIP][1] + lm[INDEX_TIP][1]) / 2
            sx, sy = filt((px * 1000, py * 1000), now)
            target = map_to_screen((sx / 1000, sy / 1000), box, screen)

            if not enabled:
                state = "PAUSED (F8)"
            elif gesture == HOVER and not pin_l and a.mode == "pinch":
                state = "scroll"
                mouse.left_up()
                if scroll_y is None:
                    scroll_y = sy
                dy = (scroll_y - sy) / 25.0          # hand up -> scroll up
                if abs(dy) >= 1:
                    mouse.scroll(int(dy))
                    scroll_y = sy
            else:
                scroll_y = None
                mouse.move(*target)
                if pin_l:
                    state = "DRAW / DRAG" if mouse.left else "CLICK"
                    mouse.left_down()
                else:
                    mouse.left_up()
                    state = "move"
                if pin_r and not was_r:
                    mouse.right_click()
                    state = "RIGHT CLICK"

            for p in lm:
                cv2.circle(frame, (int(p[0] * w), int(p[1] * h)), 3, (0, 255, 255), -1)
            cv2.circle(frame, (int(px * w), int(py * h)), 12,
                       (0, 0, 255) if pin_l else (0, 255, 0), -1 if pin_l else 2)
        else:
            stab.update("none")
            state = "no hand"
            if now - last_seen > LOST_GRACE:   # really gone: release, never stay stuck pressed
                mouse.left_up()
                left.down = False
                pen.reset()
                filt.reset()

        if state != last_state:
            extra = f" pinch={ratio:.2f}" if ratio is not None else ""
            print(f"{now - t0:7.1f}s  {state}{extra}", flush=True)
            last_state = state

        bx0, by0, bx1, by1 = box
        cv2.rectangle(frame, (int(bx0 * w), int(by0 * h)), (int(bx1 * w), int(by1 * h)), (255, 200, 0), 1)
        cv2.putText(frame, state, (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(frame, state, (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                    (0, 255, 0) if enabled else (0, 0, 255), 1)
        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    mouse.left_up()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
