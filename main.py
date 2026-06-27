"""
main.py
FlareSphere (Python Edition) - Real-time hand-tracking firesphere effect.

Controls
--------
  q / ESC   quit
  d         toggle debug overlay (landmarks, palm centers, finger counts)
  r         reset / clear all particles and rings
  f         toggle fullscreen / windowed
  Control panel window has live sliders for tuning gesture sensitivity.

The main window opens in TRUE fullscreen by default (set FULLSCREEN_DEFAULT
below to change that). The video frame is scaled to fill the screen, so for
the least stretching, set CAM_WIDTH/CAM_HEIGHT below to match your screen's
aspect ratio (e.g. 1920x1080).

Gesture rule
------------
  One open palm   -> a firesphere anchored to that hand.
  Both open palms  -> BOOST MODE: the sphere grows (bigger the further apart
                      your hands are) and pulses white-hot with lightning
                      arcs running between your palms and the sphere.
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


def nothing(_):
    pass


def setup_control_panel():
    cv2.namedWindow(WINDOW_CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_CTRL, 420, 220)
    cv2.createTrackbar("Open Threshold", WINDOW_CTRL, 4, 5, nothing)
    cv2.createTrackbar("Closed Threshold", WINDOW_CTRL, 1, 5, nothing)
    cv2.createTrackbar("Confidence Frames", WINDOW_CTRL, 4, 15, nothing)
    cv2.createTrackbar("Thumb Bias x100", WINDOW_CTRL, 115, 200, nothing)
    cv2.createTrackbar("Debug (0/1)", WINDOW_CTRL, 1, 1, nothing)


def read_control_panel(gesture_detector):
    open_t = cv2.getTrackbarPos("Open Threshold", WINDOW_CTRL)
    closed_t = cv2.getTrackbarPos("Closed Threshold", WINDOW_CTRL)
    conf_f = cv2.getTrackbarPos("Confidence Frames", WINDOW_CTRL)
    thumb_bias = cv2.getTrackbarPos("Thumb Bias x100", WINDOW_CTRL) / 100.0
    debug = cv2.getTrackbarPos("Debug (0/1)", WINDOW_CTRL) == 1
    gesture_detector.set_params(
        open_threshold=max(open_t, closed_t + 1),
        closed_threshold=closed_t,
        confidence_frames=max(conf_f, 1),
        thumb_bias=max(thumb_bias, 0.5),
    )
    return debug


def draw_hud(frame, fps, hand_results, mode, debug):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (330, 110), (15, 15, 15), -1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    cv2.putText(frame, "FlareSphere [Python]", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (90, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:5.1f}", (14, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    mode_label = {"idle": "IDLE", "single": "SINGLE-HAND", "boost": "DUAL-HAND BOOST!"}[mode]
    mode_color = (255, 255, 255) if mode == "idle" else \
                 (120, 255, 120) if mode == "single" else (140, 180, 255)
    cv2.putText(frame, f"Mode: {mode_label}", (14, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_color, 2, cv2.LINE_AA)

    y = 100
    for hr in hand_results:
        txt = f"{hr['label']}: {hr['state']} ({hr['finger_count']} fingers)"
        cv2.putText(frame, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (200, 200, 200), 1, cv2.LINE_AA)
        y += 18

    cv2.putText(frame, "q/ESC quit  |  d debug  |  r reset  |  f fullscreen", (14, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)


def draw_debug(frame, tracker, hand_results):
    for hr in hand_results:
        tracker.draw_landmarks(frame, hr["raw"])
        cx, cy = int(hr["palm_center"][0]), int(hr["palm_center"][1])
        cv2.drawMarker(frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.circle(frame, (cx, cy), int(hr["scale"]), (0, 255, 255), 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("ERROR: could not open webcam (index 0). "
              "Check that a camera is connected and not in use by another app.")
        return

    tracker = HandTracker(max_hands=2, detection_conf=0.6, tracking_conf=0.6)
    gestures = GestureDetector()

    ok, first_frame = cap.read()
    if not ok:
        print("ERROR: could not read a frame from the webcam.")
        return
    fh, fw = first_frame.shape[:2]
    fireball = FireballEffect(fw, fh)

    cv2.namedWindow(WINDOW_MAIN, cv2.WINDOW_NORMAL)
    fullscreen = FULLSCREEN_DEFAULT
    if fullscreen:
        cv2.setWindowProperty(WINDOW_MAIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    setup_control_panel()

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

            debug_panel = read_control_panel(gestures)

            hands_raw = tracker.process(frame)
            seen_labels = {h["label"] for h in hands_raw}
            gestures.prune(seen_labels)
            hand_results = [gestures.update(h) for h in hands_raw]

            fireball.update(dt, hand_results)
            frame = fireball.render(frame)

            debug = debug_panel or debug_key_toggle
            if debug:
                draw_debug(frame, tracker, hand_results)

            draw_hud(frame, fps_smooth, hand_results, fireball.mode, debug)

            cv2.imshow(WINDOW_MAIN, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('d'):
                debug_key_toggle = not debug_key_toggle
            elif key == ord('r'):
                fireball.particles.clear()
                fireball.rings.clear()
            elif key == ord('f'):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_MAIN, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()