"""Causal first-frame and recent shape priors on the equal-area aspect coordinate."""
from collections import deque
from math import log
from statistics import median

import numpy as np


MODES = ("anchored", "first_only", "recent_only")
NOISE = log(1.15)
DEPARTURE = log(1.35)
MAX_RESIDUAL = log(1.5)


class AspectMemory:
    def __init__(self, initial_box):
        self.initial = log(initial_box[2] / initial_box[3])
        self.recent = self.initial
        self.window = deque([self.initial], maxlen=7)

    def residuals(self, box, bounds):
        """Return primary and two ablation shifts before updating the state."""
        x, y, w, h = box
        current = log(w / h)
        location = median(self.window)
        spread = median(abs(value - location) for value in self.window)
        confidence = 1.0 / (1.0 + (spread / NOISE) ** 2)
        anchor_weight = 1.0 / (1.0 + ((self.recent - self.initial) / DEPARTURE) ** 2)
        prior = anchor_weight * self.initial + (1.0 - anchor_weight) * self.recent
        raw = np.asarray([prior, self.initial, self.recent]) - current
        result = confidence * np.clip(raw, -MAX_RESIDUAL, MAX_RESIDUAL)

        if x > 1 and y > 1 and x + w < bounds[0] - 1 and y + h < bounds[1] - 1:
            self.window.append(current)
            innovation = median(self.window) - self.recent
            self.recent += confidence * max(-NOISE, min(NOISE, innovation)) / 16.0
        return result


def correct(boxes, residual, strength, bounds):
    """Apply width *= exp(t), height *= exp(-t); cap t before rebuilding the box."""
    boxes = np.asarray(boxes, dtype=np.float64)
    if strength == 0:
        return boxes.copy()
    sizes = boxes[:, 2:]
    centers = boxes[:, :2] + sizes / 2
    caps = 2 * np.minimum(centers, np.asarray(bounds) - centers)
    feasible = (sizes >= 1).all(axis=1) & (sizes <= caps + 1e-10).all(axis=1)
    w, h = sizes.T
    wcap, hcap = np.maximum(1, caps).T
    lower = np.maximum(-np.log(w), np.log(h / hcap))
    upper = np.minimum(np.log(wcap / w), np.log(h))
    shift = np.clip(strength * residual / 2, lower, upper)
    active = feasible & (abs(shift) > 1e-14)
    sides = sizes[active] * np.exp(np.column_stack([shift[active], -shift[active]]))
    out = boxes.copy()
    out[active, :2] = centers[active] - sides / 2
    out[active, 2:] = sides
    return out
