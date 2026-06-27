"""
utils.py
Small math / interpolation helpers shared across the project.
(Python equivalent of the original repo's utils.js)
"""
import math
import random
import numpy as np


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def distance(p1, p2):
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def ease_out_cubic(t):
    t = clamp(t, 0.0, 1.0)
    return 1 - (1 - t) ** 3


def ease_in_out_quad(t):
    t = clamp(t, 0.0, 1.0)
    return 2 * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 2) / 2


def smooth_step_towards(current, target, dt, speed):
    """Frame-rate independent critically-damped approach (used for pos/radius/intensity)."""
    t = clamp(dt * speed, 0.0, 1.0)
    return lerp(current, target, t)


def lerp_color(c1, c2, t):
    """c1, c2 are (B, G, R) tuples."""
    t = clamp(t, 0.0, 1.0)
    return tuple(lerp(c1[i], c2[i], t) for i in range(3))


def jitter(amount):
    return random.uniform(-amount, amount)


def rand_unit_vector():
    a = random.uniform(0, 2 * math.pi)
    return (math.cos(a), math.sin(a))


def midpoint_displace(p1, p2, depth, max_offset, rng):
    """Recursive midpoint displacement -> jagged lightning-bolt point list."""
    if depth == 0:
        return [p1, p2]
    mx, my = midpoint(p1, p2)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy) or 1.0
    # perpendicular direction
    nx, ny = -dy / length, dx / length
    offset = rng.uniform(-max_offset, max_offset)
    mid = (mx + nx * offset, my + ny * offset)
    left = midpoint_displace(p1, mid, depth - 1, max_offset * 0.55, rng)
    right = midpoint_displace(mid, p2, depth - 1, max_offset * 0.55, rng)
    return left[:-1] + right