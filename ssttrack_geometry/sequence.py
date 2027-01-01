"""Align annotated HOT2020 video frames and optionally supplied original trajectories."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .tracker import CONFIGS

SPLITS = ("fit", "validation", "test")


@dataclass(frozen=True)
class Sequence:
    name: str
    paths: tuple
    ids: np.ndarray
    truth: np.ndarray


def read_xywh(path):
    with path.open(encoding="utf-8-sig") as stream:
        delimiter = "," if "," in stream.readline() else None
    boxes = np.loadtxt(path, delimiter=delimiter, ndmin=2, encoding="utf-8-sig")
    if len(boxes) < 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
        raise ValueError(f"Expected at least two finite xywh rows in {path}")
    return boxes


def load_split(root, phase, selected=None, max_frames=None):
    manifest = json.loads((CONFIGS / "splits.json").read_text(encoding="utf-8"))[phase]
    known = {row["sequence"]: row for row in manifest}
    missing = set(selected or ()) - known.keys()
    if missing:
        raise ValueError(f"Sequences not in {phase}: {sorted(missing)}")
    parent = root / ("test" if phase == "test" else "train")
    for name in sorted(set(selected or known)):
        spec = known[name]
        location = parent / name / "HSI"
        truth = read_xywh(location / "groundtruth_rect.txt")
        total = spec["total_frames"]
        if len(truth) != total or (truth[0, 2:] <= 0).any():
            raise ValueError(f"{phase}/{name}: annotation count or first-frame box differs from the paper split")
        scored = int((truth[1:, 2:] > 0).all(axis=1).sum())
        if scored != spec["scored_frames"]:
            raise ValueError(f"{phase}/{name}: number of valid annotations differs from the paper split")
        paths = {int(p.stem): p for p in location.glob("*.png") if p.stem.isdecimal()}
        start = spec["first_frame_id"]
        ids = np.arange(start, start + min(total, max_frames or total))
        try:
            frames = tuple(paths[int(i)] for i in ids)
        except KeyError as error:
            raise FileNotFoundError(f"{phase}/{name}: missing frame {error.args[0]}") from error
        yield Sequence(name, frames, ids, truth[:len(ids)])


def replay_boxes(folder, sequence):
    """Load recorded xywh boxes from a TXT file or a previous run's NPZ file."""
    binary = folder / f"{sequence.name}.npz"
    if binary.is_file():
        with np.load(binary, allow_pickle=False) as cache:
            count = len(sequence.ids) - 1
            np.testing.assert_array_equal(cache["ids"][:count], sequence.ids[1:])
            if "first_box" in cache.files:
                np.testing.assert_array_equal(cache["first_box"], sequence.truth[0])
            return cache["stock"][:count]
    boxes = read_xywh(folder / f"{sequence.name}.txt")
    np.testing.assert_array_equal(boxes[0], sequence.truth[0])
    if len(boxes) < len(sequence.ids):
        raise ValueError(f"{sequence.name}: the provided trajectory is shorter than the requested sequence")
    return boxes[1:len(sequence.ids)]


def replay_probes(folder, sequence):
    with np.load(folder / f"{sequence.name}.npz", allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["first_box"], sequence.truth[0])
        frame_id_key = "frame_id" if "frame_id" in cache.files else "first_frame_id"
        np.testing.assert_array_equal(cache[frame_id_key], sequence.ids[0])
        boxes_key = "probes" if "probes" in cache.files else "boxes"
        boxes = cache[boxes_key]
    if boxes.shape != (15, 4):
        raise ValueError(f"{sequence.name}: expected 15 first-frame predictions")
    return boxes
