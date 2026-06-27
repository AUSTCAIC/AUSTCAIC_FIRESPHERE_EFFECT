"""Offline smoke test (no webcam needed) - sanity-checks gesture math and
the fireball renderer by feeding synthetic hand landmark data."""
import math
import cv2
import numpy as np

from gesture_detector import GestureDetector
from fireball import FireballEffect

W, H = 1280, 720


def make_open_hand_landmarks(cx, cy, scale=120):
    """Build a plausible 21-point open-palm landmark set centered at (cx, cy)."""
    pts = [(cx, cy)] * 21
    pts[0] = (cx, cy + scale * 0.6)          # wrist
    mcp_y = cy + scale * 0.1
    finger_specs = [  # (mcp_idx, pip_idx, dip_idx, tip_idx, x_offset)
        (1, 2, 3, 4, -scale * 0.55),   # thumb
        (5, 6, 7, 8, -scale * 0.22),   # index
        (9, 10, 11, 12, 0.0),          # middle
        (13, 14, 15, 16, scale * 0.22),  # ring
        (17, 18, 19, 20, scale * 0.45),  # pinky
    ]
    for mcp, pip, dip, tip, xoff in finger_specs:
        pts[mcp] = (cx + xoff, mcp_y)
        pts[pip] = (cx + xoff, mcp_y - scale * 0.35)
        pts[dip] = (cx + xoff, mcp_y - scale * 0.65)
        pts[tip] = (cx + xoff, mcp_y - scale * 0.95)  # far from wrist -> "extended"
    return [(int(x), int(y)) for x, y in pts]


def make_closed_hand_landmarks(cx, cy, scale=120):
    pts = make_open_hand_landmarks(cx, cy, scale)
    # curl fingers back toward the wrist (tip close to mcp/pip distance)
    wrist = pts[0]
    out = list(pts)
    for tip_idx in (4, 8, 12, 16, 20):
        mx, my = pts[tip_idx - 2]  # pip-ish landmark, close to wrist distance
        out[tip_idx] = (int(mx), int(my + 5))
    return out


def fake_raw():
    class Dummy:
        landmark = []
    return Dummy()


def run():
    gestures = GestureDetector()
    fireball = FireballEffect(W, H)

    # Phase 1: single open hand for 30 frames (should ramp to "single" mode)
    frame = np.full((H, W, 3), (30, 20, 15), dtype=np.uint8)
    for i in range(30):
        hand = {"label": "Right", "score": 0.9,
                "landmarks": make_open_hand_landmarks(640, 420), "raw": fake_raw()}
        results = [gestures.update(hand)]
        fireball.update(1 / 30, results)
    frame = fireball.render(frame.copy())
    cv2.imwrite("/home/claude/flaresphere_py/test_single_hand.png", frame)
    print("Phase 1 (single hand) mode:", fireball.mode, "radius:", round(fireball.radius, 1))

    # Phase 2: both hands open and spread apart (should trigger BOOST + grow)
    frame2 = np.full((H, W, 3), (30, 20, 15), dtype=np.uint8)
    for i in range(40):
        spread = 300 + i * 4
        hand_l = {"label": "Left", "score": 0.9,
                  "landmarks": make_open_hand_landmarks(640 - spread // 2, 420), "raw": fake_raw()}
        hand_r = {"label": "Right", "score": 0.9,
                  "landmarks": make_open_hand_landmarks(640 + spread // 2, 420), "raw": fake_raw()}
        results = [gestures.update(hand_l), gestures.update(hand_r)]
        fireball.update(1 / 30, results)
    frame2 = fireball.render(frame2.copy())
    cv2.imwrite("/home/claude/flaresphere_py/test_boost_mode.png", frame2)
    print("Phase 2 (boost mode):", fireball.mode, "radius:", round(fireball.radius, 1),
          "particles:", len(fireball.particles))

    # Phase 3: closed hands -> should fade out (idle)
    frame3 = np.full((H, W, 3), (30, 20, 15), dtype=np.uint8)
    for i in range(60):
        hand = {"label": "Right", "score": 0.9,
                "landmarks": make_closed_hand_landmarks(640, 420), "raw": fake_raw()}
        results = [gestures.update(hand)]
        fireball.update(1 / 30, results)
    frame3 = fireball.render(frame3.copy())
    cv2.imwrite("/home/claude/flaresphere_py/test_idle_fade.png", frame3)
    print("Phase 3 (closed/idle) mode:", fireball.mode, "radius:", round(fireball.radius, 1),
          "intensity:", round(fireball.intensity, 3))


if __name__ == "__main__":
    run()