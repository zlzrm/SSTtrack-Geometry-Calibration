"""First-frame probes and box calibration in native image coordinates."""

import numpy as np


DIRECTIONS = np.array([[0., 0.], [-.2, 0.], [.2, 0.], [0., -.2], [0., .2]])

SHIFTS = np.tile(DIRECTIONS, (3, 1))

SCALES = np.repeat([1., .85, 1. / .85], len(DIRECTIONS))

MAX_CENTER_SHIFT = .25

def geometry(first):
    centers = first[:2] + first[2:] * (.5 + SHIFTS)
    dimensions = SCALES[:, None] * first[2:]
    anchors = np.column_stack((centers - .5 * dimensions, dimensions))
    anchors[0] = first
    return anchors

def probe_sequence(tracker, image, first):
    """Probe a fresh sequence and restore its standard initialized tracking state."""
    tracker.initialize(image, {"init_bbox": first.tolist()})
    anchors = geometry(first)
    predictions = []
    for anchor in anchors:
        tracker.state = anchor.tolist()
        tracker.tgt_all = []
        tracker.frame_id = 0
        result = tracker.track(image)
        predictions.append(result["target_bbox"])
    boxes = np.asarray(predictions)
    tracker.initialize(image, {"init_bbox": first.tolist()})
    if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= 0):
        raise ValueError("Invalid first-frame probe prediction")
    return dict(anchors=anchors, boxes=boxes, shifts=SHIFTS, scales=SCALES)


def calibration_factors(first_box, boxes):
    boxes = np.asarray(boxes, dtype=float)
    first_box = np.asarray(first_box, dtype=float)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or (boxes[:, 2:] <= 0).any() or not np.isfinite(boxes).all():
        raise ValueError("Invalid first-frame probe predictions")
    return np.clip(np.median(np.log(first_box[2:] / boxes[:, 2:]), axis=0), -np.log(1.5), np.log(1.5))

def correct_size(stock, factors, strength, bounds):
    stock = np.asarray(stock, dtype=float)
    if strength == 0 or np.all(np.array(factors) == 0):
        return stock.copy()
    bounds = np.asarray(bounds)
    centers = np.clip(stock[..., :2] + .5 * stock[..., 2:], .5, bounds - .5)
    maximum = 2 * np.minimum(centers, bounds - centers)
    size = np.clip(stock[..., 2:] * np.exp(strength * np.asarray(factors)), 1., maximum)
    return np.concatenate((centers - .5 * size, size), axis=-1)


def centers(boxes):
    return boxes[..., :2] + .5 * boxes[..., 2:]

def center_bias(first, predictions):
    first = np.asarray(first, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if first.shape != (4,) or predictions.shape != (15, 4):
        raise ValueError("Expected first xywh box and 15 first-frame predictions")
    if not np.isfinite(first).all() or not np.isfinite(predictions).all():
        raise ValueError("Non-finite first-frame probe")
    if np.any(first[2:] <= 0.) or np.any(predictions[:, 2:] <= 0.):
        raise ValueError("Non-positive box size")
    errors = (centers(predictions) - centers(first)) / first[2:]
    median = np.median(errors, axis=0)
    dispersion = 1.4826 * np.median(np.abs(errors - median), axis=0)
    agreement = np.abs(median) / (np.abs(median) + dispersion + 1e-12)
    bias = np.clip(median, -.25, .25)
    return {"median": bias, "agreement": bias * agreement}


def center_delta(previous, stock, dxdy, reliable):
    previous = np.asarray(previous, dtype=np.float64)
    stock = np.asarray(stock, dtype=np.float64)
    alternate = previous[..., :2] + .5 * previous[..., 2:] + dxdy
    difference = alternate - (stock[..., :2] + .5 * stock[..., 2:])
    limit = MAX_CENTER_SHIFT * previous[..., 2:]
    return np.where(np.asarray(reliable)[..., None], np.clip(difference, -limit, limit), 0.)

def shift_box(box, delta, strength, bounds):
    result = np.array(box, dtype=np.float64, copy=True)
    if strength == 0:
        return result
    new_xy = np.clip(result[..., :2] + strength * delta, 0., np.maximum(0., bounds - result[..., 2:]))
    result[..., :2] = np.where(delta != 0., new_xy, result[..., :2])
    return result


def correct_center(boxes, bias, strength, bounds):
    return shift_box(boxes, -boxes[..., 2:] * np.asarray(bias), strength, bounds)


def area_matched(factors):
    """Use one gain for both axes, keeping the pre-clipping area change fixed."""
    return float(np.mean(factors))
