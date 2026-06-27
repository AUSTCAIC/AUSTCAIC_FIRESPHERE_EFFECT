"""
fireball.py
The FlareSphere visual effect itself: a glowing particle-and-light "firesphere"
anchored to the user's palm(s), rendered with OpenCV + NumPy.

Upgrades over the original (canvas-based) project:
  - Multi-layer flame-gradient core (banded rings -> blurred into a smooth
    white-hot -> yellow -> orange -> deep-red gradient) instead of a flat
    radial gradient circle.
  - A rising/swirling ember particle system with buoyancy and cooling colors.
  - Rotating "energy" orbiters circling the core.
  - TWO-HAND BOOST MODE: showing both palms open at once grows the sphere
    (scaled by how far apart the hands are), pulses it white-hot, and arcs
    jagged lightning bolts from each palm into the sphere.
  - Screen-blend compositing (instead of flat alpha-add) so the glow looks
    like light hitting the camera sensor rather than a flat sticker.
  - Region-of-interest rendering: all the expensive blur work only happens
    in a small box around the effect, not the whole frame, so it stays fast.
"""
import math
import random

import cv2
import numpy as np

from utils import (
    clamp, distance, midpoint, lerp, lerp_color,
    ease_out_cubic, smooth_step_towards, jitter, midpoint_displace,
)

EMBER_HOT = (40, 200, 255)   # BGR bright orange/yellow (young ember)
EMBER_COLD = (5, 5, 55)      # BGR deep maroon (dying ember)
CORE_OUTER = (10, 60, 200)   # BGR deep red-orange (sphere edge)
CORE_INNER = (235, 245, 255)  # BGR near-white-yellow (sphere center)
HALO_COLOR = (40, 90, 230)   # BGR ambient bleed light


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


class FireballEffect:
    def __init__(self, frame_w, frame_h, base_radius=52, max_radius=230,
                 boost_extra_max=150, boost_distance_norm=380):
        self.pos = (frame_w * 0.5, frame_h * 0.5)
        self.target_pos = self.pos
        self.radius = 0.0
        self.target_radius = 0.0
        self.intensity = 0.0
        self.target_intensity = 0.0

        self.base_radius = base_radius
        self.max_radius = max_radius
        self.boost_extra_max = boost_extra_max
        self.boost_distance_norm = boost_distance_norm

        self.mode = "idle"          # "idle" | "single" | "boost"
        self.owner_label = None
        self.active_anchor_points = []  # palm centers feeding boost-mode arcs

        self.particles = []
        self.rings = []
        self.t = 0.0
        self.rng = random.Random()

        self.orbiters = [{
            "angle": random.uniform(0, 2 * math.pi),
            "angular_speed": random.uniform(1.4, 2.6) * random.choice([-1, 1]),
            "radius_ratio": random.uniform(1.15, 1.55),
            "size": random.randint(2, 3),
            "phase": random.uniform(0, 2 * math.pi),
        } for _ in range(7)]

    # ------------------------------------------------------------------ #
    # UPDATE
    # ------------------------------------------------------------------ #
    def update(self, dt, gesture_results):
        dt = clamp(dt, 0.0, 0.05)
        self.t += dt
        open_hands = [g for g in gesture_results if g["state"] == "Open"]

        if len(open_hands) >= 2:
            h1, h2 = open_hands[0], open_hands[1]
            mid = midpoint(h1["palm_center"], h2["palm_center"])
            spread = distance(h1["palm_center"], h2["palm_center"])
            extra = clamp(spread / self.boost_distance_norm, 0.0, 1.0) * self.boost_extra_max
            avg_scale = (h1["scale"] + h2["scale"]) / 2.0
            scale_factor = clamp(avg_scale / 120.0, 0.6, 1.8)

            new_mode = "boost"
            self.target_pos = mid
            self.target_radius = clamp(self.base_radius * scale_factor + extra,
                                        self.base_radius, self.max_radius)
            self.target_intensity = 1.3
            self.active_anchor_points = [h1["palm_center"], h2["palm_center"]]
            self.owner_label = None

        elif len(open_hands) == 1:
            h = open_hands[0]
            scale_factor = clamp(h["scale"] / 120.0, 0.6, 1.8)
            new_mode = "single"
            self.target_pos = h["palm_center"]
            self.target_radius = clamp(self.base_radius * scale_factor,
                                        self.base_radius * 0.6, self.base_radius * 1.6)
            self.target_intensity = 1.0
            self.active_anchor_points = []

            if self.owner_label is not None and self.owner_label != h["label"] \
                    and self.mode in ("single", "boost"):
                self._spawn_ring(self.pos, self.radius * 0.4, self.radius * 1.9,
                                  0.35, (60, 160, 255))
            self.owner_label = h["label"]

        else:
            new_mode = "idle"
            self.target_intensity = 0.0
            self.target_radius = max(self.radius * 0.85, 0.0)
            self.active_anchor_points = []
            self.owner_label = None

        if new_mode == "boost" and self.mode != "boost":
            self._spawn_ring(self.target_pos, self.radius * 0.3,
                              self.target_radius * 2.2, 0.5, (180, 220, 255))
        self.mode = new_mode

        pos_speed = 4.0 if self.mode == "idle" else 9.5
        self.pos = (
            smooth_step_towards(self.pos[0], self.target_pos[0], dt, pos_speed),
            smooth_step_towards(self.pos[1], self.target_pos[1], dt, pos_speed),
        )
        self.radius = smooth_step_towards(self.radius, self.target_radius, dt, 6.0)
        self.intensity = smooth_step_towards(self.intensity, self.target_intensity, dt, 5.0)

        if self.mode == "boost" and self.t % 0.4 < dt:
            self._spawn_ring(self.pos, self.radius * 0.5, self.radius * 1.6, 0.4,
                              (200, 230, 255))

        if self.intensity > 0.05 and self.radius > 2:
            spawn_n = int(self.radius / 9 * self.intensity) + (4 if self.mode == "boost" else 0)
            for _ in range(spawn_n):
                self._spawn_particle()

        for ob in self.orbiters:
            ob["angle"] += ob["angular_speed"] * dt

        self._update_particles(dt)
        self._update_rings(dt)

    def _spawn_particle(self):
        angle = self.rng.uniform(0, 2 * math.pi)
        r0 = self.radius * self.rng.uniform(0.5, 0.95)
        x = self.pos[0] + math.cos(angle) * r0
        y = self.pos[1] + math.sin(angle) * r0 * 0.82
        speed = self.rng.uniform(25, 65)
        vx = math.cos(angle) * speed * 0.35 + jitter(8)
        vy = math.sin(angle) * speed * 0.25 - self.rng.uniform(35, 90)
        life = self.rng.uniform(0.5, 1.2)
        size = self.rng.uniform(1.5, 3.4)
        self.particles.append({"x": x, "y": y, "vx": vx, "vy": vy,
                                "age": 0.0, "life": life, "size": size})

    def _spawn_ring(self, pos, r0, r1, life, color):
        self.rings.append({"pos": pos, "radius": r0, "max_radius": r1,
                            "life": 0.0, "max_life": life, "color": color})

    def _update_particles(self, dt):
        alive = []
        for p in self.particles:
            p["age"] += dt
            if p["age"] >= p["life"]:
                continue
            p["vy"] -= 30 * dt  # rising heat keeps accelerating upward
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            alive.append(p)
        self.particles = alive[-260:]  # cap for performance

    def _update_rings(self, dt):
        alive = []
        for ring in self.rings:
            ring["life"] += dt
            if ring["life"] < ring["max_life"]:
                alive.append(ring)
        self.rings = alive

    # ------------------------------------------------------------------ #
    # RENDER
    # ------------------------------------------------------------------ #
    def render(self, frame):
        h, w = frame.shape[:2]
        if self.intensity <= 0.01 and self.radius <= 1 and not self.particles and not self.rings:
            return frame

        r = max(self.radius, 1.0)
        cx, cy = self.pos
        pad = int(r * 2.6) + 40

        xs = [cx - pad, cx + pad] + [p[0] for p in self.active_anchor_points]
        ys = [cy - pad, cy + pad] + [p[1] for p in self.active_anchor_points]
        x0 = int(clamp(min(xs) - 20, 0, w - 1))
        x1 = int(clamp(max(xs) + 20, 1, w))
        y0 = int(clamp(min(ys) - 20, 0, h - 1))
        y1 = int(clamp(max(ys) + 20, 1, h))
        if x1 <= x0 or y1 <= y0:
            return frame

        roi_w, roi_h = x1 - x0, y1 - y0
        lcx, lcy = cx - x0, cy - y0

        core_layer = np.zeros((roi_h, roi_w, 3), dtype=np.float32)
        particle_layer = np.zeros((roi_h, roi_w, 3), dtype=np.float32)
        glow_layer = np.zeros((roi_h, roi_w, 3), dtype=np.float32)

        # --- ambient halo bleed ---
        cv2.circle(glow_layer, (int(lcx), int(lcy)), int(r * 2.1), HALO_COLOR, -1,
                   lineType=cv2.LINE_AA)
        gk = _odd(max(int(r * 0.9), 3))
        glow_layer = cv2.GaussianBlur(glow_layer, (gk, gk), 0)
        glow_layer *= 0.55

        # --- flame core: banded gradient, largest ring first so inner overwrites ---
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
        ck = _odd(max(int(r * 0.18), 3))
        core_layer = cv2.GaussianBlur(core_layer, (ck, ck), 0)

        # --- boost mode: white-hot pulse + lightning arcs from each palm ---
        if self.mode == "boost":
            pulse = (math.sin(self.t * 14) + 1) / 2
            cv2.circle(core_layer, (int(lcx), int(lcy)),
                       int(r * 0.5 * (0.8 + 0.3 * pulse)), (255, 255, 255), -1,
                       lineType=cv2.LINE_AA)
            for ax, ay in self.active_anchor_points:
                pts = midpoint_displace((ax - x0, ay - y0), (lcx, lcy),
                                         depth=4, max_offset=18, rng=self.rng)
                pts_arr = np.array(pts, dtype=np.int32)
                cv2.polylines(particle_layer, [pts_arr], False, (255, 230, 160), 2,
                              lineType=cv2.LINE_AA)
                cv2.polylines(particle_layer, [pts_arr], False, (255, 255, 255), 1,
                              lineType=cv2.LINE_AA)

        # --- expanding shock rings ---
        for ring in self.rings:
            t = clamp(ring["life"] / ring["max_life"], 0.0, 1.0)
            rad = int(lerp(ring["radius"], ring["max_radius"], ease_out_cubic(t)))
            alpha = 1 - t
            color = tuple(c * alpha for c in ring["color"])
            rx, ry = ring["pos"][0] - x0, ring["pos"][1] - y0
            cv2.circle(particle_layer, (int(rx), int(ry)), max(rad, 1), color, 2,
                       lineType=cv2.LINE_AA)

        # --- ember particles (rising, cooling) ---
        for p in self.particles:
            t = p["age"] / p["life"]
            color = lerp_color(EMBER_HOT, EMBER_COLD, t)
            fade = 1 - t
            color = tuple(c * fade for c in color)
            size = max(int(p["size"] * (1 - t * 0.5)), 1)
            cv2.circle(particle_layer, (int(p["x"] - x0), int(p["y"] - y0)), size,
                       color, -1, lineType=cv2.LINE_AA)

        # --- orbiting energy sparks ---
        for ob in self.orbiters:
            rad_off = r * ob["radius_ratio"] * (0.85 + 0.15 * math.sin(self.t * 3 + ob["phase"]))
            ox = lcx + math.cos(ob["angle"]) * rad_off
            oy = lcy + math.sin(ob["angle"]) * rad_off * 0.82
            cv2.circle(particle_layer, (int(ox), int(oy)), ob["size"], (210, 255, 255), -1,
                       lineType=cv2.LINE_AA)

        particle_layer = cv2.GaussianBlur(particle_layer, (3, 3), 0)

        combined = (core_layer + glow_layer + particle_layer) * self.intensity
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        blended = 255.0 - (255.0 - roi) * (255.0 - np.clip(combined, 0, 255)) / 255.0
        frame[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame