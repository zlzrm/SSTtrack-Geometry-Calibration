"""Video-weighted tracking metrics and paired whole-video uncertainty."""
import csv
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

THRESHOLDS = np.arange(0.0, 1.01, 0.05)
SCORES = ("auc", "sr75", "dp20", "mean_iou", "center_error_px")
SEED = 20261213
DRAWS = 20_000


def measure(boxes, truth, bounds):
    """Score xywh trajectories without the initialization frame."""
    if boxes.shape != truth.shape or truth.ndim != 2 or truth.shape[1] != 4:
        raise ValueError("Boxes and annotations must be aligned N-by-4 arrays")
    valid = (truth[:, 2:] > 0).all(axis=1)
    if not valid.any():
        raise ValueError("No valid annotations after initialization")
    pred, label = boxes[valid], truth[valid]
    xy = np.clip(pred[:, :2], 0, bounds)
    gt_xy = np.clip(label[:, :2], 0, bounds)
    wh = np.clip(pred[:, 2:], 0, bounds - xy)
    gt_wh = np.clip(label[:, 2:], 0, bounds - gt_xy)
    sides = np.maximum(0., np.minimum(xy + wh, gt_xy + gt_wh) - np.maximum(xy, gt_xy))
    intersection = sides.prod(axis=1)
    union = wh.prod(axis=1) + gt_wh.prod(axis=1) - intersection
    iou = intersection / (union + np.finfo(float).eps)
    error = (pred[:, :2] - label[:, :2]) + .5 * (pred[:, 2:] - label[:, 2:])
    distance = np.linalg.norm(error, axis=1)
    return {
        "auc": float((iou[:, None] >= THRESHOLDS).mean(axis=1).mean()),
        "sr75": float((iou >= .75).mean()),
        "dp20": float((distance <= 20).mean()),
        "mean_iou": float(iou.mean()),
        "center_error_px": float(distance.mean()),
    }


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}{path.suffix}")
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, result):
    atomic_write(path, lambda p: p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def save_metrics(path, rows):
    if not rows:
        raise ValueError("No metrics to save")
    columns = ("sequence", "frames", "method", *SCORES)

    def write(file):
        with file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    atomic_write(path, write)


def load_metrics(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return [dict(sequence=r["sequence"], frames=int(r["frames"]), method=r["method"],
                     **{k: float(r[k]) for k in SCORES}) for r in csv.DictReader(handle)]


def paired_metrics(rows, pairs, draws=DRAWS, seed=SEED):
    by_method = {}
    for row in rows:
        cases = by_method.setdefault(row["method"], {})
        name = row["sequence"]
        if name in cases:
            raise ValueError(f"Duplicate metric row for {row['method']}/{name}")
        cases[name] = row
    names = sorted(next(iter(by_method.values())))
    means = {}
    for method, cases in by_method.items():
        if sorted(cases) != names:
            raise ValueError(f"Different sequence lists for {method}")
        means[method] = {k: float(np.mean([cases[name][k] for name in names])) for k in SCORES}
    draw = np.random.default_rng(seed).integers(len(names), size=(draws, len(names)))
    comparisons = {}
    for a, b in pairs:
        result = {}
        for key in SCORES:
            scale = 1 if key == "center_error_px" else 100
            delta = scale * np.array([by_method[a][n][key] - by_method[b][n][key] for n in names])
            positive = -delta if key == "center_error_px" else delta
            result[key] = dict(change=float(delta.mean()), ci95=np.percentile(delta[draw].mean(1), [2.5, 97.5]).tolist(),
                               wins=int((positive > 1e-10).sum()), losses=int((positive < -1e-10).sum()),
                               ties=int((abs(positive) <= 1e-10).sum()))
        comparisons[f"{a}_minus_{b}"] = result
    frames = sum(next(iter(by_method.values()))[name]["frames"] for name in names)
    return dict(videos=len(names), frames=frames, seed=seed, draws=draws, means=means, comparisons=comparisons)
