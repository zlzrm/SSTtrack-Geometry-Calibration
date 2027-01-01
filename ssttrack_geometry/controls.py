"""Recompute the single-probe, common-offset and mismatched-video center controls."""
import argparse
from pathlib import Path

import numpy as np

from .calibration import center_bias, centers, correct_center, shift_box
from .metrics import measure, paired_metrics, save_json, save_metrics, SCORES
from .sequence import SPLITS, load_split
from .tracker import POLICY, load_policy


def records(folder, dataset, split):
    rows = []
    for sequence in load_split(dataset, split):
        with np.load(folder / "tracks" / f"{sequence.name}.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"], sequence.ids[1:])
            np.testing.assert_array_equal(archive["first_box"], sequence.truth[0])
            row = {key: archive[key] for key in ("stock", "three", "full", "bounds", "first_box", "probes")}
        initial = row["first_box"]
        bias = center_bias(initial, row["probes"])["median"]
        errors = centers(row["probes"]) - centers(initial)
        rows.append(dict(sequence=sequence.name, truth=sequence.truth[1:], bias=bias,
                         single=np.clip(errors[0] / initial[2:], -.25, .25),
                         pixel=np.median(errors, axis=0), **row))
    return rows


def score(row, boxes):
    return measure(boxes, row["truth"], row["bounds"])


def common_offsets(training, grid):
    common_initial = np.median([row["pixel"] for row in training], axis=0)
    errors = []
    for row in training:
        valid = (row["truth"][:, 2:] > 0).all(axis=1)
        errors.append(np.median(centers(row["three"][valid]) - centers(row["truth"][valid]), axis=0))
    common_followup = np.median(errors, axis=0)
    curve = [np.mean([score(r, shift_box(r["three"], -common_followup, strength, r["bounds"]))["auc"]
                       for r in training]) for strength in grid]
    return common_initial, common_followup, grid[int(np.argmax(curve))]


def evaluate(target, alpha, initial, followup, tuned_alpha):
    result = []
    for i, row in enumerate(target):
        three, stock, bounds = (row[k] for k in ("three", "stock", "bounds"))
        boxes = {
            "three": three, "stock": stock,
            "full": correct_center(three, row["bias"], alpha, bounds),
            "center_only": correct_center(stock, row["bias"], alpha, bounds),
            "center_single": correct_center(three, row["single"], alpha, bounds),
            "pixel_first": shift_box(three, -initial, alpha, bounds),
            "pixel_trained": shift_box(three, -followup, tuned_alpha, bounds),
        }
        np.testing.assert_allclose(boxes["full"], row["full"], rtol=0, atol=1e-10)
        metrics = {mode: score(row, boxes[mode]) for mode in boxes}
        mismatch = [score(row, correct_center(three, donor["bias"], alpha, bounds))
                    for j, donor in enumerate(target) if i != j]
        metrics["other_sequence_mean"] = {key: float(np.mean([m[key] for m in mismatch])) for key in SCORES}
        frame_count = int((row["truth"][:, 2:] > 0).all(axis=1).sum())
        result.extend(dict(sequence=row["sequence"], frames=frame_count, method=mode, **values)
                      for mode, values in metrics.items())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-run", type=Path, required=True)
    parser.add_argument("--hot2020", type=Path, required=True, help="HOT2020 whispers root for fitting")
    parser.add_argument("--target-run", type=Path, required=True)
    parser.add_argument("--target-data", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=POLICY)
    args = parser.parse_args()
    policy = load_policy(args.policy)
    training = records(args.fit_run, args.hot2020, "fit")
    test = records(args.target_run, args.target_data, args.split)
    initial, followup, strength = common_offsets(training, policy["fit_grids"]["center"])
    rows = evaluate(test, policy["center"]["median"], initial, followup, strength)
    pairs = [("full", mode) for mode in ("three", "center_single", "pixel_first", "pixel_trained", "other_sequence_mean")]
    pairs += [("center_only", "stock")]
    result = paired_metrics(rows, pairs)
    result["offsets"] = dict(first=initial.tolist(), trained=followup.tolist(), trained_strength=strength)
    save_json(args.output / "center_controls.json", result)
    save_metrics(args.output / "center_controls.csv", rows)


if __name__ == "__main__":
    main()
