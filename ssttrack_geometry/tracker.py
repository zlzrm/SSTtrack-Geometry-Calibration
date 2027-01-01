"""Apply the first-frame and causal refinements to native SSTtrack output boxes."""
from collections import deque
import json
from pathlib import Path

import numpy as np

from .aspect import AspectMemory, correct as correct_aspect, MODES as ASPECT_MODES
from .boundary import BoundaryProfile, adjust
from .calibration import (
    area_matched, calibration_factors, center_bias, center_delta, centers,
    correct_center, correct_size, probe_sequence, shift_box,
)
from .images import as_mosaic
from .motion import consensus, motion, transported_centers
from .parts import PartGeometry

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MAIN = ("stock", "size", "size_motion", "three", "full")
MOTION_MODE = "motion_compensated_history"
POLICY = CONFIGS / "frozen.json"


def load_policy(path=POLICY):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class GeometryRefiner:
    """Read native boxes and the current image without modifying the search state."""

    def __init__(self, first_image, first_box, probes, policy=None, ablations=False):
        self.policy = load_policy() if policy is None else policy
        self.first_box = np.asarray(first_box, dtype=float)
        self.bounds = np.array(first_image.shape[:2][::-1])
        self.factors = calibration_factors(self.first_box, probes)
        self.bias = center_bias(self.first_box, probes)
        self.previous_image = first_image.copy()
        self.previous_box = self.first_box.copy()
        mosaic = as_mosaic(first_image)
        self.boundary = BoundaryProfile(mosaic, self.first_box)
        self.history = deque(maxlen=self.policy["motion_model"]["maximum_lags"])
        self.ablations = ablations
        if ablations:
            self.single_bias = np.clip((centers(probes[0]) - centers(self.first_box)) / self.first_box[2:], -.25, .25)
            self.parts = PartGeometry(mosaic, self.first_box)
            self.aspect = AspectMemory(self.first_box)

    def motion_offsets(self, image, stock):
        signals, _ = motion(self.previous_image, image, self.previous_box)
        self.history.append((self.previous_box, stock, signals))
        cfg = self.policy["motion_model"]
        previous = np.stack([item[0] for item in self.history])
        stocks = np.stack([item[1] for item in self.history])
        vectors = [{key: np.asarray([item[2][mode][key] for item in self.history])
                    for key in ("dxdy", "reliable", "inliers", "points")}
                   for mode in ("gray", "spectral")]
        move, confidence = consensus(*vectors, previous[:, 2:], cfg)
        result = {
            "motion_delta": transported_centers(previous, stocks, move, confidence, cfg, len(previous))[-1]
        }
        if self.ablations:
            result["motion_one_step_delta"] = transported_centers(previous, stocks, move, confidence, cfg, 1)[-1]
            for mode, values in zip(("gray", "spectral"), vectors):
                confidence = np.where(values["reliable"], values["inliers"] / np.maximum(values["points"], 1), 0.)
                result[f"motion_{mode}_delta"] = transported_centers(
                    previous, stocks, values["dxdy"], confidence, cfg, len(previous)
                )[-1]
                result[f"motion_{mode}_one_delta"] = center_delta(
                    previous[-1], stock, values["dxdy"][-1], values["reliable"][-1]
                )
        self.previous_box = stock.copy()
        self.previous_image = image.copy()
        return result

    def step(self, image, native_box):
        """Return output boxes and feature deltas used for fitting and diagnostics."""
        if image.shape != self.previous_image.shape:
            raise ValueError("Frame dimensions or band count changed within one sequence")
        stock = np.asarray(native_box, dtype=float)
        if stock.shape != (4,) or not np.isfinite(stock).all() or np.any(stock[2:] <= 0):
            raise ValueError("Expected one finite native xywh box with positive side lengths")
        bounds = self.bounds
        size = correct_size(stock, self.factors, self.policy["size"], bounds)
        signals = self.motion_offsets(image, stock)
        motion_gain = self.policy["motion"][MOTION_MODE]
        moved = shift_box(size, signals["motion_delta"], motion_gain, bounds)
        mosaic = as_mosaic(image)
        delta, accepted = self.boundary.size_change(mosaic, moved)
        signals.update(boundary_delta=delta, boundary_accepted=accepted)
        boundary_gain = self.policy["boundary"]["spectral"]
        three = adjust(moved[None], delta[0][None], boundary_gain, bounds)[0]
        center_gain = self.policy["center"]["median"]
        median = self.bias["median"]
        boxes = {
            "stock": stock, "size": size, "size_motion": moved, "three": three,
            "full": correct_center(three, median, center_gain, bounds),
        }
        if self.ablations:
            self.add_ablations(boxes, signals, mosaic, delta, accepted)
        return boxes, signals

    def add_ablations(self, boxes, signals, mosaic, delta, accepted):
        stock, size, moved, three = (boxes[key] for key in ("stock", "size", "size_motion", "three"))
        policy, bounds = self.policy, self.bounds
        median, gain = self.bias["median"], policy["center"]["median"]
        gamma = policy["boundary"]["spectral"]
        shared = accepted[0] & accepted[1]
        boxes.update(
            size_isotropic=correct_size(stock, area_matched(self.factors), policy["size"], bounds),
            motion_only=shift_box(stock, signals["motion_delta"], policy["motion"][MOTION_MODE], bounds),
            center_only=correct_center(stock, median, gain, bounds),
            geometry=correct_center(size, median, gain, bounds),
            geometry_motion=correct_center(moved, median, gain, bounds),
            center_single=correct_center(three, self.single_bias, gain, bounds),
            center_agreement=correct_center(three, self.bias["agreement"], policy["center"]["agreement"], bounds),
            center_global=correct_center(three, policy["center_global_bias"], policy["center"]["global"], bounds),
            gray_boundary=adjust(moved[None], delta[1][None], gamma, bounds)[0],
            magnitude_boundary=adjust(moved[None], delta[2][None], gamma, bounds)[0],
            boundary_shared_spectral=adjust(moved[None], (delta[0] * shared)[None], gamma, bounds)[0],
            boundary_shared_gray=adjust(moved[None], (delta[1] * shared)[None], gamma, bounds)[0],
        )
        for mode in ("gray", "spectral", "one_step"):
            boxes["motion_" + mode] = shift_box(
                size, signals[f"motion_{mode}_delta"], policy["motion"][MOTION_MODE], bounds
            )
        for mode in ("gray", "spectral"):
            boxes[f"motion_{mode}_one"] = shift_box(
                size, signals[f"motion_{mode}_one_delta"], policy["motion"][f"calibrated_{mode}_025"], bounds
            )
        for mode, change in self.parts.size_change(mosaic, three).items():
            signals[f"parts_{mode}_delta"] = change
            boxes[f"parts_{mode}"] = adjust(three[None], change[None], policy["parts"][mode], bounds)[0]
        residuals = self.aspect.residuals(three, bounds)
        signals["aspect_residuals"] = residuals
        for mode, residual in zip(ASPECT_MODES, residuals):
            boxes[f"aspect_{mode}"] = correct_aspect(three[None], np.array([residual]), policy["aspect"][mode], bounds)[0]


class CalibratedSSTtrack:
    """Wrap an upstream SSTtrack instance for online tracking."""

    def __init__(self, native, variant="full", policy=None):
        if variant not in MAIN:
            raise ValueError(f"Choose one of {MAIN}")
        self.native = native
        self.variant = variant
        self.policy = load_policy() if policy is None else policy
        self.refiner = None

    def initialize(self, image, info):
        import torch

        with torch.no_grad():
            box = np.asarray(info["init_bbox"], dtype=float)
            probes = probe_sequence(self.native, image, box)["boxes"]
        self.refiner = GeometryRefiner(image, box, probes, self.policy)

    def track(self, image, info=None, seq_name="seq_name"):
        if self.refiner is None:
            raise RuntimeError("Call initialize on the annotated first frame")
        native = self.native.track(image, info, seq_name)
        boxes, _ = self.refiner.step(image, native["target_bbox"])
        return {**native, "target_bbox": boxes[self.variant].tolist()}
