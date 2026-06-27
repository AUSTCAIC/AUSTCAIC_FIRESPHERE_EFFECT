"""Offline smoke test (no webcam needed): single-hand sphere, merged
two-hand sphere, throw mechanic, and the HUD panel (incl. the long
"MERGED" label that used to overflow) render correctly."""
import cv2
import numpy as np

from gesture_detector import GestureDetector
from fireball import FireballEffect
import main as appmain

W, H = 1280, 720


def make_open_hand_landmarks(cx, cy, scale=160):
    pts = [(cx, cy)] * 21
    pts[0] = (cx, cy + scale * 0.6)
    mcp_y = cy + scale * 0.1
    finger_specs = [
        (1, 2, 3, 4, -scale * 0.55), (5, 6, 7, 8, -scale * 0.22),
        (9, 10, 11, 12, 0.0), (13, 14, 15, 16, scale * 0.22),
        (17, 18, 19, 20, scale * 0.45),
    ]
    for mcp, pip, dip, tip, xoff in finger_specs:
        pts[mcp] = (cx + xoff, mcp_y)
        pts[pip] = (cx + xoff, mcp_y - scale * 0.35)
        pts[dip] = (cx + xoff, mcp_y - scale * 0.65)
        pts[tip] = (cx + xoff, mcp_y - scale * 0.95)
    return [(int(x), int(y)) for x, y in pts]


def fake_raw():
    class Dummy:
        landmark = []
    return Dummy()


def hand(label, cx, cy, scale=160):
    return {"label": label, "score": 0.9,
            "landmarks": make_open_hand_landmarks(cx, cy, scale), "raw": fake_raw()}


def run():
    gestures = GestureDetector()
    fs = FireballEffect(W, H)

    for _ in range(20):
        fs.update(1 / 30, [gestures.update(hand("Right", 460, 420))])
    print("Single-hand mode:", fs.mode, "radius:", round(fs.radius, 1))
    frame1 = np.full((H, W, 3), (30, 20, 15), dtype=np.uint8)
    fs.render(frame1)
    appmain.draw_hud(frame1, 24.3, [gestures.update(hand("Right", 460, 420))], fs)
    cv2.imwrite("/home/claude/flaresphere_py/test_single_hud.png", frame1)

    for _ in range(20):
        results = [gestures.update(hand("Left", 460, 420)), gestures.update(hand("Right", 820, 420))]
        fs.update(1 / 30, results)
    print("Merged mode:", fs.mode, "radius:", round(fs.radius, 1))
    frame2 = np.full((H, W, 3), (30, 20, 15), dtype=np.uint8)
    fs.render(frame2)
    appmain.draw_hud(frame2, 9.8, results, fs)  # low FPS on purpose -> checks HUD doesn't break
    cv2.imwrite("/home/claude/flaresphere_py/test_merged_hud.png", frame2)

    # throw: rapid scale growth + sideways motion on one hand
    cx, cy, scale = 740, 420, 160
    for i in range(14):
        scale += 45
        cx += 30
        results = [gestures.update(hand("Left", cx, cy, scale)), gestures.update(hand("Right", 1000, 420))]
        fs.update(1 / 30, results)
    print("After throw -> projectiles:", len(fs.projectiles), "mode:", fs.mode)
    for _ in range(6):
        fs.update(1 / 30, [gestures.update(hand("Right", 1000, 420))])
    frame3 = np.full((H, W, 3), (30, 20, 15), dtype=np.uint8)
    fs.render(frame3)
    cv2.imwrite("/home/claude/flaresphere_py/test_throw2.png", frame3)
    print("Projectile still alive after a few more frames:", len(fs.projectiles) > 0)


if __name__ == "__main__":
    run()