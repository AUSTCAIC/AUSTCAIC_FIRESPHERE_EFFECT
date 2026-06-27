# FlareSphere — Python Edition

A real-time hand-tracking **firesphere** effect built with `opencv-python`, `mediapipe`, and `numpy`.

## How it behaves

- **One hand open** -> a small firesphere anchored to that palm.
- **Both hands open** -> instantly ONE bigger, white-hotter MERGED sphere
  (no need to bring hands close together).
- **Close one hand while opening the other** -> the sphere hands off
  smoothly to your new hand.
- **THROW**: thrust a hand (or both hands, for the merged sphere) toward
  the camera quickly -- detected from how fast the hand's on-screen size is
  growing -- and the orb launches off as a flying projectile in the
  direction of your hand's motion (plus a small "rushing at the viewer"
  push), with a comet trail, then fades out.

## Files

```
main.py              entry point — camera loop, HUD, controls
hand_tracker.py        MediaPipe Hands wrapper
gesture_detector.py    open/closed palm classifier with temporal smoothing
fireball.py            the firesphere engine: orb, merge, throw mechanic
utils.py               math/interpolation helpers
smoke_test.py          offline test (no webcam) — renders sample PNGs
requirements.txt
```

## Setup

```bash
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py
```

## Controls

| Key         | Action                                                                                                     |
| ----------- | ---------------------------------------------------------------------------------------------------------- |
| `q` / `Esc` | quit                                                                                                       |
| `d`         | toggle debug overlay (landmarks, palm centers, finger counts)                                              |
| `r`         | clear all particles/trails/rings (keeps the live orb)                                                      |
| `f`         | toggle fullscreen / windowed                                                                               |
| `c`         | toggle the tuning **Control Panel** (hidden by default — nothing pops up at start besides the camera view) |

**Control Panel** sliders (open with `c`):

- **Open / Closed Threshold** — how many extended fingers count as open/closed
- **Confidence Frames** — frames needed before a gesture state flips (raise to reduce flicker)
- **Thumb Bias** — sensitivity for detecting an extended thumb
- **Throw Threshold** — how fast a hand must be approaching the camera (in
  on-screen-size growth per second) to trigger a throw. Lower = throws
  trigger more easily; raise it if normal hand movement launches spheres
  accidentally.
- **Debug (0/1)** — same as pressing `d`

Slider values persist even while the panel is closed -- closing it with `c`
just hides the window, it doesn't reset your tuning.

## Tracking at a distance

`hand_tracker.py` uses lower MediaPipe confidence thresholds (0.5) than the
defaults, specifically so hands that are smaller in frame (farther from
the camera) still get picked up. If you get false
positives instead, raise `detection_conf`/`tracking_conf` back up in
`main.py`. Camera resolution also matters here: `CAM_WIDTH`/`CAM_HEIGHT` in
`main.py` defaults to 1280x720 -- a higher resolution gives MediaPipe's
detector more pixels to find a small/far hand in, at some FPS cost.

## How the throw mechanic actually works (and why it used to fail)

Each hand has a rolling tracker that estimates its 2D screen velocity and
how fast its on-screen size is growing (a proxy for moving toward the
camera, since MediaPipe doesn't give reliable absolute depth). Crossing the
Throw Threshold detaches the current orb into a projectile launched with
that velocity, plus a radial push away from the frame center so it reads as
"flying at the viewer" even with little sideways hand motion.

An earlier version had no limit on that velocity estimate, so a single
noisy frame (a small landmark misdetection, which is common and normal)
could produce an enormous spurious velocity -- on the order of
**10,000+ px/sec** measured in testing. That sent the projectile flying off
the edge of the frame within 1-2 frames: invisible, which looked exactly
like "the throw isn't working". Both the raw per-frame velocity estimate
_and_ the final launch speed are now hard-capped, so a real throw always
gets a few visible frames of flight, and jitter can't accidentally launch
or destroy a projectile.

## How merge/anti-jitter work

- **Merge**: with two hands open, the orb's target position is the midpoint
  of both hands' _smoothed_ palm positions (averaged over the last few
  frames to kill landmark jitter), and its target radius is clamped to
  something clearly bigger than either single-hand size.
- **Anti-jitter**: feeding raw, noisy per-frame landmark positions straight
  into the sphere's target position is barely visible on a small orb but
  very visible on a large one (a few pixels of wobble reads as "glitching").
  Smoothing position over a short rolling window before using it fixed this;
  the merged sphere also follows its target slightly more slowly than the
  single-hand sphere, since jitter is more visible at that size.

## How the rendering is done (the OpenCV part)

Each orb (small, merged, or a flying projectile) is drawn in its own small
region-of-interest, in layers:

1. **Ambient halo** — for a _large_ orb, drawn and Gaussian-blurred at
   reduced resolution then upscaled (a full-resolution blur with a
   kernel that scales with radius was the cause of an earlier slowdown
   in merged mode). For a _small_ orb, this downsampling is skipped
   entirely since blurring that small a region is already cheap -- this
   keeps the single-hand sphere full quality instead of looking soft.
2. **Flame core** — six concentric color-graded rings, largest-to-smallest,
   blurred into a smooth white -> yellow -> orange -> red gradient, with a
   subtle sine/cosine flicker.
3. **Merge extras** — an extra white-hot pulsing circle plus jagged
   lightning polylines (recursive midpoint displacement) from each
   contributing hand into the merged core.
4. **Embers & orbiters** — small particles for rising embers and rotating
   sparks, lightly blurred for softness.
5. **Projectile trail** — faded copies of the orb at its last few positions,
   for the comet-tail look while thrown.
6. **Compositing** — all layers are summed then **screen-blended** onto the
   frame (`255 - (255-a)*(255-b)/255`), which avoids harsh clipping and
   looks more like light hitting the lens than a flat sticker.

## Notes

- Run on a machine with a webcam; `cv2.VideoCapture(0)` opens the default one.
- `smoke_test.py` sanity-checks the system without a webcam — single-hand
  sphere, merged sphere, the HUD at both (including the long "MERGED - BIG
  SPHERE!" label that used to overflow the old fixed-size panel), the throw
  mechanic surviving multiple frames — writing PNGs you can inspect directly.
