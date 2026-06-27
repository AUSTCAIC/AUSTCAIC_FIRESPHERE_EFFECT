# FlareSphere — Python Edition

A real-time hand-tracking **firesphere** effect built with `opencv-python`,
`mediapipe`, and `numpy`.

## Files

```
main.py              entry point — camera loop, HUD, controls
hand_tracker.py        MediaPipe Hands wrapper
gesture_detector.py    open/closed palm classifier with temporal smoothing
fireball.py            the FireSystem: multi-orb engine, merge/split, throw
utils.py               math/interpolation helpers
smoke_test.py          offline test (no webcam) — renders sample PNGs
requirements.txt
```

## setup environment

install python 3.11 first
py -3.11 -m venv venv
venv\Scripts\activate

## Setup

```bash
python -m pip install -r requirements.txt
python main.py
```

## Controls

| Key         | Action                                                        |
| ----------- | ------------------------------------------------------------- |
| `q` / `Esc` | quit                                                          |
| `d`         | toggle debug overlay (landmarks, palm centers, finger counts) |
| `r`         | clear all particles/trails/rings (keeps current orbs)         |
| `f`         | toggle fullscreen / windowed                                  |

**Control Panel** sliders:

- **Open / Closed Threshold** — how many extended fingers count as open/closed
- **Confidence Frames** — frames needed before a gesture state flips (raise to reduce flicker)
- **Thumb Bias** — sensitivity for detecting an extended thumb
- **Throw Threshold** — how fast a hand must be approaching the camera (in
  on-screen-size growth per second) to trigger a throw. Lower = throws
  trigger more easily; raise it if normal hand movement is launching
  spheres accidentally.
- **Debug (0/1)** — same as pressing `d`

## Notes

- Run on a machine with a webcam; `cv2.VideoCapture(0)` opens the default one.
- `smoke_test.py` sanity-checks the whole system without a webcam — it
  simulates two hands appearing apart, brought close (merge), pulled apart
  (split), and a rapid forward motion (throw), writing PNGs you can inspect.
- The throw-detection threshold depends on your camera's resolution and
  field of view; if throws trigger too easily or not at all, adjust the
  **Throw Threshold** slider live rather than editing code.
