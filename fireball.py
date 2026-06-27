"""
fireball.py
The FlareSphere visual engine: a single glowing "orb" anchored to the
user's hand(s), rendered with OpenCV + NumPy.

Behavior:
  - One hand open  -> a small firesphere anchored to that palm.
  - Both hands open -> INSTANTLY one bigger, white-hotter merged sphere
    (no need to bring hands close together).
  - Closing one hand while opening the other hands the sphere off smoothly.
  - THROW: thrust a hand (or both hands, for the merged sphere) toward the
    camera quickly -- detected from how fast the hand's on-screen size is
    growing -- and the orb launches off as a free-flying projectile in the
    direction of your hand's motion (plus a radial "rushing at the viewer"
    push so it reads as a throw even with little sideways movement), with
    a comet trail, then fades out.
  - Anti-jitter: each hand's position is smoothed over a short rolling
    window before being used as the orb's target (this is what fixed the
    "glitchy jumping" on the big sphere), while velocity/throw detection
    uses the raw frame-to-frame deltas so throws stay snappy/responsive.
  - Rendering cost is kept low for the big merged sphere via a reduced-
    resolution halo blur, but that downsampling is SKIPPED for small orbs
    (their region is already cheap) so the small sphere keeps full quality.
"""
"""
fireball.py
The FlareSphere visual engine: a single glowing "orb" anchored to the
user's hand(s), rendered with OpenCV + NumPy.

Behavior:
  - One hand open  -> a small firesphere anchored to that palm.
  - Both hands open -> INSTANTLY one bigger, white-hotter merged sphere
    (no need to bring hands close together).
  - Closing one hand while opening the other hands the sphere off smoothly.
  - THROW: thrust a hand (or both hands, for the merged sphere) toward the
    camera quickly -- detected from how fast the hand's on-screen size is
    growing -- and the orb launches off as a free-flying projectile in the
    direction of your hand's motion (plus a radial "rushing at the viewer"
    push so it reads as a throw even with little sideways movement), with
    a comet trail, then fades out.
  - Anti-jitter: each hand's position is smoothed over a short rolling
    window before being used as the orb's target (this is what fixed the
    "glitchy jumping" on the big sphere), while velocity/throw detection
    uses the raw frame-to-frame deltas so throws stay snappy/responsive.
  - Rendering cost is kept low for the big merged sphere via a reduced-
    resolution halo blur, but that downsampling is SKIPPED for small orbs
    (their region is already cheap) so the small sphere keeps full quality.
"""
import math
import random
from collections import deque

import cv2
import numpy as np

from utils import (
    clamp, distance, midpoint, lerp, lerp_color,
    ease_out_cubic, smooth_step_towards, jitter, midpoint_displace,
)

EMBER_HOT = (40, 200, 255)     # BGR bright orange/yellow (young ember)
EMBER_COLD = (5, 5, 55)        # BGR deep maroon (dying ember)
CORE_OUTER = (10, 60, 200)     # BGR deep red-orange (sphere edge)
CORE_INNER = (235, 245, 255)   # BGR near-white-yellow (sphere center)
HALO_COLOR = (40, 90, 230)     # BGR ambient bleed light


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


class _HandTrack:
    """Smoothed position (anti-jitter, for where the orb is drawn) +
    raw-delta velocity (snappy, for throw detection) per hand."""
    MAX_VEL = 1600.0        # px/s -- caps single-frame landmark-jitter spikes
    MAX_SCALE_VEL = 1400.0  # px/s

    def __init__(self, smooth_len=5):
        self.pos_buf = deque(maxlen=smooth_len)
        self.smoothed_pos = None
        self.raw_prev_pos = None
        self.raw_prev_scale = None
        self.raw_prev_t = None
        self.vel = (0.0, 0.0)
        self.scale_vel = 0.0

    def push(self, pos, scale, t):
        self.pos_buf.append(pos)
        xs = [p[0] for p in self.pos_buf]
        ys = [p[1] for p in self.pos_buf]
        self.smoothed_pos = (sum(xs) / len(xs), sum(ys) / len(ys))

        if self.raw_prev_pos is not None and self.raw_prev_t is not None:
            dt = max(t - self.raw_prev_t, 1e-4)
            raw_vel = ((pos[0] - self.raw_prev_pos[0]) / dt,
                       (pos[1] - self.raw_prev_pos[1]) / dt)
            raw_scale_vel = (scale - self.raw_prev_scale) / dt

            # Reject single-frame landmark-jitter spikes (a brief misdetection
            # can otherwise look like a multi-thousand-px/s "throw" velocity,
            # which launches a projectile so fast it flies off-screen in 1-2
            # frames -- invisible -- which is exactly what made throws look
            # like they "weren't working".
            speed = math.hypot(raw_vel[0], raw_vel[1])
            if speed > self.MAX_VEL:
                k = self.MAX_VEL / speed
                raw_vel = (raw_vel[0] * k, raw_vel[1] * k)
            raw_scale_vel = clamp(raw_scale_vel, -self.MAX_SCALE_VEL, self.MAX_SCALE_VEL)

            # light smoothing only -- stays snappy enough to catch a fast throw
            self.vel = (lerp(self.vel[0], raw_vel[0], 0.6),
                        lerp(self.vel[1], raw_vel[1], 0.6))
            self.scale_vel = lerp(self.scale_vel, raw_scale_vel, 0.6)

        self.raw_prev_pos = pos
        self.raw_prev_scale = scale
        self.raw_prev_t = t


class FireballEffect:
    def __init__(self, frame_w, frame_h, base_radius=52, max_radius=230,
                 throw_scale_vel_threshold=130, throw_min_scale=50,
                 throw_force=2.6, forward_rush_speed=160,
                 projectile_life=0.75, throw_cooldown=0.5):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.pos = (frame_w * 0.5, frame_h * 0.5)
        self.target_pos = self.pos
        self.radius = 0.0
        self.target_radius = 0.0
        self.intensity = 0.0
        self.target_intensity = 0.0

        self.base_radius = base_radius
        self.max_radius = max_radius
        self.throw_scale_vel_threshold = throw_scale_vel_threshold
        self.throw_min_scale = throw_min_scale
        self.throw_force = throw_force
        self.forward_rush_speed = forward_rush_speed
        self.projectile_life = projectile_life
        self.throw_cooldown = throw_cooldown

        self.mode = "idle"          # "idle" | "single" | "merged"
        self.owner_labels = []
        self.hand_tracks = {}       # label -> _HandTrack
        self.throw_cooldown_until = 0.0

        self.particles = []
        self.rings = []
        self.projectiles = []
        self.t = 0.0
        self.rng = random.Random()
        self.orbiters = self._make_orbiters(7)

    # ------------------------------------------------------------------ #
    def _make_orbiters(self, n):
        return [{
            "angle": random.uniform(0, 2 * math.pi),
            "angular_speed": random.uniform(1.4, 2.6) * random.choice([-1, 1]),
            "radius_ratio": random.uniform(1.15, 1.55),
            "size": random.randint(2, 3),
            "phase": random.uniform(0, 2 * math.pi),
        } for _ in range(n)]

    def _spawn_ring(self, pos, r0, r1, life, color):
        self.rings.append({"pos": pos, "radius": r0, "max_radius": r1,
                            "life": 0.0, "max_life": life, "color": color})

    def _spawn_particle_into(self, particles, pos, radius):
        angle = self.rng.uniform(0, 2 * math.pi)
        r0 = radius * self.rng.uniform(0.5, 0.95)
        x = pos[0] + math.cos(angle) * r0
        y = pos[1] + math.sin(angle) * r0 * 0.82
        speed = self.rng.uniform(25, 65)
        vx = math.cos(angle) * speed * 0.35 + jitter(8)
        vy = math.sin(angle) * speed * 0.25 - self.rng.uniform(35, 90)
        life = self.rng.uniform(0.45, 1.0)
        size = self.rng.uniform(1.5, 3.2)
        particles.append({"x": x, "y": y, "vx": vx, "vy": vy,
                           "age": 0.0, "life": life, "size": size})

    @staticmethod
    def _update_particle_list(particles, dt, cap=200):
        alive = []
        for p in particles:
            p["age"] += dt
            if p["age"] >= p["life"]:
                continue
            p["vy"] -= 30 * dt
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            alive.append(p)
        return alive[-cap:]

    def _update_rings(self, dt):
        alive = []
        for ring in self.rings:
            ring["life"] += dt
            if ring["life"] < ring["max_life"]:
                alive.append(ring)
        self.rings = alive

    # ------------------------------------------------------------------ #
    # UPDATE
    # ------------------------------------------------------------------ #
    def update(self, dt, gesture_results):
        dt = clamp(dt, 0.0, 0.05)
        self.t += dt

        present_labels = {g["label"] for g in gesture_results}
        for label in list(self.hand_tracks.keys()):
            if label not in present_labels:
                del self.hand_tracks[label]

        open_hands = {g["label"]: g for g in gesture_results if g["state"] == "Open"}
        for label, g in open_hands.items():
            track = self.hand_tracks.setdefault(label, _HandTrack())
            track.push(g["palm_center"], g["scale"], self.t)

        n_open = len(open_hands)
        if n_open >= 2:
            labels = list(open_hands.keys())[:2]
            h1, h2 = open_hands[labels[0]], open_hands[labels[1]]
            t1, t2 = self.hand_tracks[labels[0]], self.hand_tracks[labels[1]]
            mid = midpoint(t1.smoothed_pos, t2.smoothed_pos)
            spread = distance(t1.smoothed_pos, t2.smoothed_pos)
            avg_scale = (h1["scale"] + h2["scale"]) / 2.0
            scale_factor = clamp(avg_scale / 120.0, 0.6, 1.9)
            extra = clamp(spread / 420.0, 0.0, 1.0) * 60  # mild size flavor from spread

            new_mode = "merged"
            self.target_pos = mid
            self.target_radius = clamp(self.base_radius * 1.55 * scale_factor + extra,
                                        self.base_radius * 1.3, self.max_radius)
            self.target_intensity = 1.3
            self.owner_labels = labels

        elif n_open == 1:
            label = next(iter(open_hands))
            g = open_hands[label]
            track = self.hand_tracks[label]
            scale_factor = clamp(g["scale"] / 120.0, 0.55, 1.9)

            new_mode = "single"
            self.target_pos = track.smoothed_pos
            self.target_radius = clamp(self.base_radius * scale_factor,
                                        self.base_radius * 0.55, self.base_radius * 1.6)
            self.target_intensity = 1.0

            if self.owner_labels and label not in self.owner_labels \
                    and self.mode in ("single", "merged"):
                self._spawn_ring(self.pos, self.radius * 0.4, self.radius * 1.9,
                                  0.35, (60, 160, 255))
            self.owner_labels = [label]

        else:
            new_mode = "idle"
            self.target_intensity = 0.0
            self.target_radius = max(self.radius * 0.85, 0.0)
            self.owner_labels = []

        if new_mode == "merged" and self.mode != "merged":
            self._spawn_ring(self.target_pos, self.radius * 0.3,
                              self.target_radius * 2.0, 0.45, (200, 225, 255))
        self.mode = new_mode

        pos_speed = 4.0 if self.mode == "idle" else (8.0 if self.mode == "merged" else 11.0)
        self.pos = (
            smooth_step_towards(self.pos[0], self.target_pos[0], dt, pos_speed),
            smooth_step_towards(self.pos[1], self.target_pos[1], dt, pos_speed),
        )
        self.radius = smooth_step_towards(self.radius, self.target_radius, dt, 7.0)
        self.intensity = smooth_step_towards(self.intensity, self.target_intensity, dt, 6.0)

        self._check_throw()

        if self.intensity > 0.05 and self.radius > 2:
            spawn_n = int(self.radius / 14 * self.intensity) + (3 if self.mode == "merged" else 0)
            for _ in range(spawn_n):
                self._spawn_particle_into(self.particles, self.pos, self.radius)

        for ob in self.orbiters:
            ob["angle"] += ob["angular_speed"] * dt

        self.particles = self._update_particle_list(self.particles, dt, cap=220)
        self._update_rings(dt)
        self._update_projectiles(dt)

    def _check_throw(self):
        if self.mode == "idle" or not self.owner_labels:
            return
        if self.t < self.throw_cooldown_until:
            return
        tracks = [self.hand_tracks[l] for l in self.owner_labels if l in self.hand_tracks]
        if not tracks:
            return
        max_scale_vel = max(t.scale_vel for t in tracks)
        if max_scale_vel > self.throw_scale_vel_threshold and self.intensity > 0.25 and self.radius > 8:
            avg_vel = (sum(t.vel[0] for t in tracks) / len(tracks),
                       sum(t.vel[1] for t in tracks) / len(tracks))
            self._launch_projectile(avg_vel)
            self.throw_cooldown_until = self.t + self.throw_cooldown
            self.radius = 0.0
            self.target_radius = 0.0
            self.intensity = 0.0
            self.target_intensity = 0.0
            self.particles = []

    def _launch_projectile(self, hand_vel):
        cx, cy = self.pos
        # radial push away from frame-center -> reads as "flying at the
        # viewer" even when the hand barely moved sideways
        dirx, diry = cx - self.frame_w / 2, cy - self.frame_h / 2
        dist = max(math.hypot(dirx, diry), 1e-3)
        rx, ry = dirx / dist, diry / dist
        vx = hand_vel[0] * self.throw_force + rx * self.forward_rush_speed
        vy = hand_vel[1] * self.throw_force + ry * self.forward_rush_speed
        # hard safety cap -- guarantees the projectile is always on screen
        # long enough to actually see, regardless of any upstream velocity
        # estimate (this is what was making throws look broken: an
        # occasional spike sent it flying off-frame within 1-2 frames)
        speed = math.hypot(vx, vy)
        max_launch_speed = 950.0
        if speed > max_launch_speed:
            k = max_launch_speed / speed
            vx, vy = vx * k, vy * k
        base_r = max(self.radius, 16)
        self.projectiles.append({
            "pos": self.pos, "vel": (vx, vy),
            "radius": base_r, "base_radius": base_r,
            "intensity": max(self.intensity, 0.9),
            "age": 0.0, "life": self.projectile_life,
            "trail": [], "particles": [], "orbiters": self._make_orbiters(5),
        })

    def _update_projectiles(self, dt):
        alive = []
        for p in self.projectiles:
            p["age"] += dt
            t = p["age"] / p["life"]
            if t >= 1.0:
                continue
            p["trail"].append((p["pos"], p["radius"]))
            if len(p["trail"]) > 6:
                p["trail"].pop(0)
            p["pos"] = (p["pos"][0] + p["vel"][0] * dt, p["pos"][1] + p["vel"][1] * dt)
            p["vel"] = (p["vel"][0] * 1.01, p["vel"][1] * 1.01)  # accelerates slightly -- feels thrown
            if t < 0.25:
                gt = t / 0.25
                p["radius"] = lerp(p["base_radius"], p["base_radius"] * 1.5, ease_out_cubic(gt))
                p["intensity"] = lerp(p["intensity"], 1.4, 0.35)
            else:
                ft = (t - 0.25) / 0.75
                p["radius"] = lerp(p["base_radius"] * 1.5, p["base_radius"] * 0.3, ft)
                p["intensity"] = lerp(p["intensity"], 0.0, clamp(ft * 1.1, 0, 1))
            if random.random() < 0.6:
                self._spawn_particle_into(p["particles"], p["pos"], p["radius"])
            p["particles"] = self._update_particle_list(p["particles"], dt, cap=80)
            for ob in p["orbiters"]:
                ob["angle"] += ob["angular_speed"] * dt
            out_of_bounds = (p["pos"][0] < -250 or p["pos"][0] > self.frame_w + 250 or
                              p["pos"][1] < -250 or p["pos"][1] > self.frame_h + 250)
            if not out_of_bounds:
                alive.append(p)
        self.projectiles = alive

    # ------------------------------------------------------------------ #
    # RENDER
    # ------------------------------------------------------------------ #
    def _draw_orb(self, frame, orb, anchor_points=None, trail=None):
        h, w = frame.shape[:2]
        r = max(orb["radius"], 1.0)
        if orb["intensity"] <= 0.01 and r <= 1.5 and not orb["particles"]:
            return
        cx, cy = orb["pos"]
        pad = int(r * 2.6) + 40

        xs = [cx - pad, cx + pad]
        ys = [cy - pad, cy + pad]
        if anchor_points:
            xs += [p[0] for p in anchor_points]
            ys += [p[1] for p in anchor_points]
        if trail:
            xs += [tp[0][0] for tp in trail]
            ys += [tp[0][1] for tp in trail]

        x0 = int(clamp(min(xs) - 20, 0, w - 1))
        x1 = int(clamp(max(xs) + 20, 1, w))
        y0 = int(clamp(min(ys) - 20, 0, h - 1))
        y1 = int(clamp(max(ys) + 20, 1, h))
        if x1 <= x0 or y1 <= y0:
            return

        roi_w, roi_h = x1 - x0, y1 - y0
        lcx, lcy = cx - x0, cy - y0

        core_layer = np.zeros((roi_h, roi_w, 3), dtype=np.float32)
        particle_layer = np.zeros((roi_h, roi_w, 3), dtype=np.float32)

        if trail:
            n = len(trail)
            for i, (tpos, trad) in enumerate(trail):
                fade = (i + 1) / (n + 1) * 0.5
                tx, ty = tpos[0] - x0, tpos[1] - y0
                color = tuple(c * fade for c in CORE_OUTER)
                cv2.circle(particle_layer, (int(tx), int(ty)), max(int(trad * 0.6), 2),
                           color, -1, lineType=cv2.LINE_AA)

        # --- ambient halo bleed ---
        # Only downsample-then-blur (cheap, for the big merged sphere) when
        # the region is actually large. Small single-hand orbs blur at full
        # resolution -- that region is tiny anyway, so it's still cheap, and
        # it keeps the small sphere looking crisp instead of slightly soft.
        biggest_side = max(roi_w, roi_h)
        halo_scale = clamp(150.0 / biggest_side, 0.3, 1.0) if biggest_side > 170 else 1.0
        sw, sh = max(int(roi_w * halo_scale), 4), max(int(roi_h * halo_scale), 4)
        small_halo = np.zeros((sh, sw, 3), dtype=np.float32)
        cv2.circle(small_halo, (int(lcx * halo_scale), int(lcy * halo_scale)),
                   max(int(r * 2.1 * halo_scale), 1), HALO_COLOR, -1, lineType=cv2.LINE_AA)
        gk = _odd(clamp(int(r * halo_scale * 0.9), 3, 27))
        small_halo = cv2.GaussianBlur(small_halo, (gk, gk), 0)
        if halo_scale != 1.0:
            glow_layer = cv2.resize(small_halo, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        else:
            glow_layer = small_halo
        glow_layer = glow_layer * 0.55

        # --- flame core: banded gradient ---
        num_rings = 6
        for i in range(num_rings, 0, -1):
            frac = i / num_rings
            ring_r = max(r * frac, 1)
            t_color = 1 - frac
            color = lerp_color(CORE_OUTER, CORE_INNER, t_color ** 1.4)
            jx = math.sin(self.t * 9 + i * 1.7) * r * 0.04
            jy = math.cos(self.t * 7 + i * 2.1) * r * 0.03 - r * 0.06 * t_color
            axes = (int(ring_r), int(ring_r * (1.12 - 0.10 * t_color)))
            cv2.ellipse(core_layer, (int(lcx + jx), int(lcy + jy)), axes, 0, 0, 360,
                        color, -1, lineType=cv2.LINE_AA)
        ck = _odd(clamp(int(r * 0.18), 3, 35))
        core_layer = cv2.GaussianBlur(core_layer, (ck, ck), 0)

        if anchor_points:
            pulse = (math.sin(self.t * 14) + 1) / 2
            cv2.circle(core_layer, (int(lcx), int(lcy)),
                       int(r * 0.5 * (0.8 + 0.3 * pulse)), (255, 255, 255), -1,
                       lineType=cv2.LINE_AA)
            for ax, ay in anchor_points:
                pts = midpoint_displace((ax - x0, ay - y0), (lcx, lcy),
                                         depth=4, max_offset=18, rng=self.rng)
                pts_arr = np.array(pts, dtype=np.int32)
                cv2.polylines(particle_layer, [pts_arr], False, (255, 230, 160), 2,
                              lineType=cv2.LINE_AA)
                cv2.polylines(particle_layer, [pts_arr], False, (255, 255, 255), 1,
                              lineType=cv2.LINE_AA)

        for p in orb["particles"]:
            t = p["age"] / p["life"]
            color = lerp_color(EMBER_HOT, EMBER_COLD, t)
            color = tuple(c * (1 - t) for c in color)
            size = max(int(p["size"] * (1 - t * 0.5)), 1)
            cv2.circle(particle_layer, (int(p["x"] - x0), int(p["y"] - y0)), size,
                       color, -1, lineType=cv2.LINE_AA)

        for ob in orb["orbiters"]:
            rad_off = r * ob["radius_ratio"] * (0.85 + 0.15 * math.sin(self.t * 3 + ob["phase"]))
            ox = lcx + math.cos(ob["angle"]) * rad_off
            oy = lcy + math.sin(ob["angle"]) * rad_off * 0.82
            cv2.circle(particle_layer, (int(ox), int(oy)), ob["size"], (210, 255, 255), -1,
                       lineType=cv2.LINE_AA)

        particle_layer = cv2.GaussianBlur(particle_layer, (3, 3), 0)

        combined = (core_layer + glow_layer + particle_layer) * orb["intensity"]
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        blended = 255.0 - (255.0 - roi) * (255.0 - np.clip(combined, 0, 255)) / 255.0
        frame[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

    def _draw_rings(self, frame):
        for ring in self.rings:
            t = clamp(ring["life"] / ring["max_life"], 0.0, 1.0)
            rad = int(lerp(ring["radius"], ring["max_radius"], ease_out_cubic(t)))
            alpha = 1 - t
            color = tuple(int(c * alpha) for c in ring["color"])
            cx, cy = int(ring["pos"][0]), int(ring["pos"][1])
            cv2.circle(frame, (cx, cy), max(rad, 1), color, 2, lineType=cv2.LINE_AA)

    def render(self, frame):
        if self.mode != "idle" or self.radius > 1 or self.particles or self.rings:
            anchors = None
            if self.mode == "merged":
                anchors = [self.hand_tracks[l].smoothed_pos for l in self.owner_labels
                           if l in self.hand_tracks]
            self._draw_orb(frame, {
                "pos": self.pos, "radius": self.radius, "intensity": self.intensity,
                "particles": self.particles, "orbiters": self.orbiters,
            }, anchor_points=anchors)
        for p in self.projectiles:
            self._draw_orb(frame, p, trail=p["trail"])
        self._draw_rings(frame)
        return frame

    def clear_effects(self):
        """Used by the 'r' reset key -- clears particles/trails/rings, keeps the live orb."""
        self.particles.clear()
        self.rings.clear()
        self.projectiles.clear()