"""
main.py
FlareSphere (Python Edition) - Real-time hand-tracking firesphere effect,
plus an optional fire-eyes face effect.

Controls
--------
  q / ESC   quit
  d         toggle debug overlay (landmarks, palm centers, finger counts)
  r         reset / clear all particles, trails and rings (keeps the orb)
  f         toggle fullscreen / windowed
  c         toggle the tuning Control Panel (hidden by default)

Gesture rules
-------------
  One open palm   -> a small firesphere anchored to that hand.
  Both palms open  -> one bigger, white-hotter MERGED sphere immediately.
  Close one hand while opening the other -> the sphere hands off smoothly.
  THROW: move a hand (or both, for the merged sphere) toward the camera
      quickly and it launches off as a flying projectile with a comet trail.

The main window opens in TRUE fullscreen by default. The Control Panel
(tuning sliders) is hidden until you press 'c' -- nothing pops up at start
besides the camera view.
"""
import time

import cv2

from hand_tracker import HandTracker
from gesture_detector import GestureDetector
from fireball import FireballEffect


WINDOW_MAIN = "FlareSphere - Python Edition"
WINDOW_CTRL = "Control Panel"

CAM_WIDTH, CAM_HEIGHT = 1280, 720
FULLSCREEN_DEFAULT = True
FONT = cv2.FONT_HERSHEY_SIMPLEX


def nothing(_):
    pass


# ---------------------------------------------------------------------- #
# small drawing helpers (rounded HUD panel + flame icon)
# ---------------------------------------------------------------------- #
def draw_rounded_rect(img, pt1, pt2, radius, color, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    radius = max(min(radius, (x2 - x1) // 2, (y2 - y1) // 2), 1)
    if thickness < 0:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx, cy in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                       (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
            cv2.circle(img, (cx, cy), radius, color, -1)
    else:
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)


def draw_flame_icon(img, center, size):
    cx, cy = int(center[0]), int(center[1])
    s = size
    cv2.ellipse(img, (cx, cy + int(s * 0.12)), (int(s * 0.55), int(s * 0.82)), 0, 0, 360,
                (20, 80, 220), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + int(s * 0.22)), (int(s * 0.34), int(s * 0.54)), 0, 0, 360,
                (40, 170, 255), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + int(s * 0.32)), (int(s * 0.15), int(s * 0.24)), 0, 0, 360,
                (230, 245, 255), -1, cv2.LINE_AA)


def text_size(text, scale, thickness):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    return tw, th, base


def draw_text_shadowed(frame, text, x, y, scale, color, thickness):
    cv2.putText(frame, text, (x + 1, y + 1), FONT, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------- #
def draw_hud(frame, fps, hand_results, fire_system):
    h, w = frame.shape[:2]

    mode_labels = {"idle": "IDLE", "single": "SINGLE-HAND", "merged": "MERGED - BIG SPHERE!"}
    mode_colors = {"idle": (255, 255, 255), "single": (120, 255, 120), "merged": (140, 180, 255)}
    mode_label = mode_labels[fire_system.mode]
    mode_color = mode_colors[fire_system.mode]

    lines = [(f"FPS {fps:4.1f}", (255, 255, 255), 0.5, 1),
             (f"MODE: {mode_label}", mode_color, 0.54, 2)]
    if fire_system.projectiles:
        lines.append((f"Projectiles: {len(fire_system.projectiles)}", (180, 220, 255), 0.44, 1))
    for hr in hand_results:
        txt = f"{hr['label']}: {hr['state']} ({hr['finger_count']} fingers)"
        col = (140, 255, 160) if hr["state"] == "Open" else (170, 170, 170)
        lines.append((txt, col, 0.44, 1))

    pad_x, pad_y, line_gap = 16, 12, 9
    icon_w = 30
    title = "FlareSphere"
    title_w, title_h, title_base = text_size(title, 0.66, 2)

    # --- compute panel size from the ACTUAL widest line, every frame ---
    # (this is what fixes the long "MERGED - BIG SPHERE!" label overflowing
    # a fixed-size box: the box is sized to the content, not the other way
    # around)
    max_text_w = title_w
    metrics = []
    total_h = pad_y + title_h + title_base + line_gap
    for text, color, scale, thick in lines:
        tw, th, base = text_size(text, scale, thick)
        max_text_w = max(max_text_w, tw)
        metrics.append((th, base))
        total_h += th + base + line_gap
    total_h += pad_y - line_gap

    panel_w = min(icon_w + max_text_w + pad_x * 2 + 12, w - 20)
    panel_h = min(total_h, h - 20)

    ox, oy = 8, 8
    overlay = frame.copy()
    draw_rounded_rect(overlay, (ox, oy), (ox + panel_w, oy + panel_h), 14, (14, 15, 20), -1)
    frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    draw_rounded_rect(frame, (ox, oy), (ox + panel_w, oy + panel_h), 14, (50, 150, 255), 2)
    cv2.rectangle(frame, (ox, oy + 10), (ox + 4, oy + panel_h - 10), (60, 170, 255), -1)

    text_x = ox + pad_x + icon_w
    draw_flame_icon(frame, (ox + pad_x + icon_w // 2, oy + pad_y + title_h // 2 + 2), icon_w)

    y = oy + pad_y + title_h
    draw_text_shadowed(frame, title, text_x, y, 0.66, (90, 220, 255), 2)
    y += title_base + line_gap

    for (text, color, scale, thick), (th, base) in zip(lines, metrics):
        y += th
        draw_text_shadowed(frame, text, text_x, y, scale, color, thick)
        y += base + line_gap

    # --- bottom hint strip, also sized to its own text ---
    hint = "q/ESC quit | d debug | r reset | f fullscreen | c controls"
    hw, hh, hbase = text_size(hint, 0.42, 1)
    hx0, hy0 = 10, h - hh - hbase - 16
    hx1, hy1 = hx0 + hw + 16, h - 8
    hint_overlay = frame.copy()
    draw_rounded_rect(hint_overlay, (hx0, hy0), (hx1, hy1), 8, (14, 15, 20), -1)
    frame[:] = cv2.addWeighted(hint_overlay, 0.5, frame, 0.5, 0)
    draw_text_shadowed(frame, hint, hx0 + 8, hy1 - 8, 0.42, (190, 190, 190), 1)


def draw_debug(frame, tracker, hand_results):
    for hr in hand_results:
        tracker.draw_landmarks(frame, hr["raw"])
        cx, cy = int(hr["palm_center"][0]), int(hr["palm_center"][1])
        cv2.drawMarker(frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.circle(frame, (cx, cy), int(hr["scale"]), (0, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------- #
# Control panel: hidden by default, toggled with 'c'. Values persist in
# `params` across open/close so toggling it never resets your tuning.
# ---------------------------------------------------------------------- #
"""
main.py
FlareSphere (Python Edition) - Real-time hand-tracking firesphere effect.

Controls
--------
  q / ESC   quit
  d         toggle debug overlay (landmarks, palm centers, finger counts)
  r         reset / clear all particles, trails and rings (keeps the orb)
  f         toggle fullscreen / windowed
  c         toggle the tuning Control Panel (hidden by default)

Gesture rules
-------------
  One open palm   -> a small firesphere anchored to that hand.
  Both palms open  -> one bigger, white-hotter MERGED sphere immediately.
  Close one hand while opening the other -> the sphere hands off smoothly.
  THROW: move a hand (or both, for the merged sphere) toward the camera
      quickly and it launches off as a flying projectile with a comet trail.

The main window opens in TRUE fullscreen by default. The Control Panel
(tuning sliders) is hidden until you press 'c' -- nothing pops up at start
besides the camera view.
"""
import time

import cv2

from hand_tracker import HandTracker
from gesture_detector import GestureDetector
from fireball import FireballEffect

WINDOW_MAIN = "FlareSphere - Python Edition"
WINDOW_CTRL = "Control Panel"

CAM_WIDTH, CAM_HEIGHT = 1280, 720
FULLSCREEN_DEFAULT = True
FONT = cv2.FONT_HERSHEY_SIMPLEX


def nothing(_):
    pass


# ---------------------------------------------------------------------- #
# small drawing helpers (rounded HUD panel + flame icon)
# ---------------------------------------------------------------------- #
def draw_rounded_rect(img, pt1, pt2, radius, color, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    radius = max(min(radius, (x2 - x1) // 2, (y2 - y1) // 2), 1)
    if thickness < 0:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx, cy in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                       (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
            cv2.circle(img, (cx, cy), radius, color, -1)
    else:
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)


def draw_flame_icon(img, center, size):
    cx, cy = int(center[0]), int(center[1])
    s = size
    cv2.ellipse(img, (cx, cy + int(s * 0.12)), (int(s * 0.55), int(s * 0.82)), 0, 0, 360,
                (20, 80, 220), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + int(s * 0.22)), (int(s * 0.34), int(s * 0.54)), 0, 0, 360,
                (40, 170, 255), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + int(s * 0.32)), (int(s * 0.15), int(s * 0.24)), 0, 0, 360,
                (230, 245, 255), -1, cv2.LINE_AA)


def text_size(text, scale, thickness):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    return tw, th, base


def draw_text_shadowed(frame, text, x, y, scale, color, thickness):
    cv2.putText(frame, text, (x + 1, y + 1), FONT, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------- #
def draw_hud(frame, fps, hand_results, fire_system):
    h, w = frame.shape[:2]

    mode_labels = {"idle": "IDLE", "single": "SINGLE-HAND", "merged": "MERGED - BIG SPHERE!"}
    mode_colors = {"idle": (255, 255, 255), "single": (120, 255, 120), "merged": (140, 180, 255)}
    mode_label = mode_labels[fire_system.mode]
    mode_color = mode_colors[fire_system.mode]

    lines = [(f"FPS {fps:4.1f}", (255, 255, 255), 0.5, 1),
             (f"MODE: {mode_label}", mode_color, 0.54, 2)]
    if fire_system.projectiles:
        lines.append((f"Projectiles: {len(fire_system.projectiles)}", (180, 220, 255), 0.44, 1))
    for hr in hand_results:
        txt = f"{hr['label']}: {hr['state']} ({hr['finger_count']} fingers)"
        col = (140, 255, 160) if hr["state"] == "Open" else (170, 170, 170)
        lines.append((txt, col, 0.44, 1))

    pad_x, pad_y, line_gap = 16, 12, 9
    icon_w = 30
    title = "FlareSphere"
    title_w, title_h, title_base = text_size(title, 0.66, 2)

    # --- compute panel size from the ACTUAL widest line, every frame ---
    # (this is what fixes the long "MERGED - BIG SPHERE!" label overflowing
    # a fixed-size box: the box is sized to the content, not the other way
    # around)
    max_text_w = title_w
    metrics = []
    total_h = pad_y + title_h + title_base + line_gap
    for text, color, scale, thick in lines:
        tw, th, base = text_size(text, scale, thick)
        max_text_w = max(max_text_w, tw)
        metrics.append((th, base))
        total_h += th + base + line_gap
    total_h += pad_y - line_gap

    panel_w = min(icon_w + max_text_w + pad_x * 2 + 12, w - 20)
    panel_h = min(total_h, h - 20)

    ox, oy = 8, 8
    overlay = frame.copy()
    draw_rounded_rect(overlay, (ox, oy), (ox + panel_w, oy + panel_h), 14, (14, 15, 20), -1)
    frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    draw_rounded_rect(frame, (ox, oy), (ox + panel_w, oy + panel_h), 14, (50, 150, 255), 2)
    cv2.rectangle(frame, (ox, oy + 10), (ox + 4, oy + panel_h - 10), (60, 170, 255), -1)

    text_x = ox + pad_x + icon_w
    draw_flame_icon(frame, (ox + pad_x + icon_w // 2, oy + pad_y + title_h // 2 + 2), icon_w)

    y = oy + pad_y + title_h
    draw_text_shadowed(frame, title, text_x, y, 0.66, (90, 220, 255), 2)
    y += title_base + line_gap

    for (text, color, scale, thick), (th, base) in zip(lines, metrics):
        y += th
        draw_text_shadowed(frame, text, text_x, y, scale, color, thick)
        y += base + line_gap

    # --- bottom hint strip, also sized to its own text ---
    hint = "q/ESC quit | d debug | r reset | f fullscreen | c controls"
    hw, hh, hbase = text_size(hint, 0.42, 1)
    hx0, hy0 = 10, h - hh - hbase - 16
    hx1, hy1 = hx0 + hw + 16, h - 8
    hint_overlay = frame.copy()
    draw_rounded_rect(hint_overlay, (hx0, hy0), (hx1, hy1), 8, (14, 15, 20), -1)
    frame[:] = cv2.addWeighted(hint_overlay, 0.5, frame, 0.5, 0)
    draw_text_shadowed(frame, hint, hx0 + 8, hy1 - 8, 0.42, (190, 190, 190), 1)


def draw_debug(frame, tracker, hand_results):
    for hr in hand_results:
        tracker.draw_landmarks(frame, hr["raw"])
        cx, cy = int(hr["palm_center"][0]), int(hr["palm_center"][1])
        cv2.drawMarker(frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.circle(frame, (cx, cy), int(hr["scale"]), (0, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------- #
# Control panel: hidden by default, toggled with 'c'. Values persist in
# `params` across open/close so toggling it never resets your tuning.
# ---------------------------------------------------------------------- #
def make_control_panel(params):
    state = {"open": False}

    def open_panel():
        cv2.namedWindow(WINDOW_CTRL, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_CTRL, 420, 260)
        cv2.createTrackbar("Open Threshold", WINDOW_CTRL, params["open_t"], 5, nothing)
        cv2.createTrackbar("Closed Threshold", WINDOW_CTRL, params["closed_t"], 5, nothing)
        cv2.createTrackbar("Confidence Frames", WINDOW_CTRL, params["conf_f"], 15, nothing)
        cv2.createTrackbar("Thumb Bias x100", WINDOW_CTRL, params["thumb_bias"], 200, nothing)
        cv2.createTrackbar("Throw Threshold", WINDOW_CTRL, params["throw_threshold"], 400, nothing)
        cv2.createTrackbar("Debug (0/1)", WINDOW_CTRL, params["debug"], 1, nothing)
        state["open"] = True

    def close_panel():
        if state["open"]:
            cv2.destroyWindow(WINDOW_CTRL)
        state["open"] = False

    def toggle():
        close_panel() if state["open"] else open_panel()

    def sync():
        if state["open"]:
            params["open_t"] = cv2.getTrackbarPos("Open Threshold", WINDOW_CTRL)
            params["closed_t"] = cv2.getTrackbarPos("Closed Threshold", WINDOW_CTRL)
            params["conf_f"] = cv2.getTrackbarPos("Confidence Frames", WINDOW_CTRL)
            params["thumb_bias"] = cv2.getTrackbarPos("Thumb Bias x100", WINDOW_CTRL)
            params["throw_threshold"] = cv2.getTrackbarPos("Throw Threshold", WINDOW_CTRL)
            params["debug"] = cv2.getTrackbarPos("Debug (0/1)", WINDOW_CTRL)
        return params

    return toggle, sync, state


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("ERROR: could not open webcam (index 0). "
              "Check that a camera is connected and not in use by another app.")
        return

    # Lower confidence thresholds = hands are tracked from farther away
    # (smaller in frame), at a small cost in false-positive resistance.
    tracker = HandTracker(max_hands=2, detection_conf=0.5, tracking_conf=0.5)
    gestures = GestureDetector()

    ok, first_frame = cap.read()
    if not ok:
        print("ERROR: could not read a frame from the webcam.")
        return
    fh, fw = first_frame.shape[:2]
    fire_system = FireballEffect(fw, fh)

    cv2.namedWindow(WINDOW_MAIN, cv2.WINDOW_NORMAL)
    fullscreen = FULLSCREEN_DEFAULT
    if fullscreen:
        cv2.setWindowProperty(WINDOW_MAIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    params = {"open_t": 4, "closed_t": 1, "conf_f": 4, "thumb_bias": 115,
              "throw_threshold": 130, "debug": 1}
    toggle_panel, sync_panel, panel_state = make_control_panel(params)

    prev_time = time.time()
    fps_smooth = 0.0
    debug_key_toggle = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror -> selfie view

            now = time.time()
            dt = max(now - prev_time, 1e-4)
            prev_time = now
            fps = 1.0 / dt
            fps_smooth = fps if fps_smooth == 0 else (fps_smooth * 0.9 + fps * 0.1)

            sync_panel()
            gestures.set_params(
                open_threshold=max(params["open_t"], params["closed_t"] + 1),
                closed_threshold=params["closed_t"],
                confidence_frames=max(params["conf_f"], 1),
                thumb_bias=max(params["thumb_bias"] / 100.0, 0.5),
            )
            fire_system.throw_scale_vel_threshold = max(params["throw_threshold"], 40)

            hands_raw = tracker.process(frame)
            seen_labels = {h["label"] for h in hands_raw}
            gestures.prune(seen_labels)
            hand_results = [gestures.update(h) for h in hands_raw]

            fire_system.update(dt, hand_results)
            frame = fire_system.render(frame)

            debug = (params["debug"] == 1) or debug_key_toggle
            if debug:
                draw_debug(frame, tracker, hand_results)

            draw_hud(frame, fps_smooth, hand_results, fire_system)

            cv2.imshow(WINDOW_MAIN, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('d'):
                debug_key_toggle = not debug_key_toggle
            elif key == ord('r'):
                fire_system.clear_effects()
            elif key == ord('f'):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_MAIN, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
            elif key == ord('c'):
                toggle_panel()
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()