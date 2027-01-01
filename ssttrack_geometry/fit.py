"""Recompute fitting curves from the 30 HOT2020 training sequences."""
import argparse
import json
from pathlib import Path

import numpy as np

from .aspect import MODES as ASPECT_MODES, correct as correct_aspect
from .boundary import MODES as BOUNDARY_MODES, adjust
from .calibration import calibration_factors, center_bias, correct_center, correct_size, shift_box
from .metrics import measure, save_json
from .sequence import load_split
from .tracker import MOTION_MODE, POLICY, load_policy


def fit_candidates(row):
    first, probes, bounds = (row[k] for k in ("first_box", "probes", "bounds"))
    factors = calibration_factors(first, probes)
    bias = center_bias(first, probes)
    stock, size, moved, three = (row[k] for k in ("stock", "size", "size_motion", "three"))
    candidates = {
        ("size", "size"): lambda alpha: correct_size(stock, factors, alpha, bounds),
        ("motion", MOTION_MODE): lambda alpha: shift_box(size, row["feat_motion_delta"], alpha, bounds),
    }
    for i, mode in enumerate(BOUNDARY_MODES):
        change = row["feat_boundary_delta"][:, i]
        candidates["boundary", mode] = lambda alpha, delta=change: adjust(moved, delta, alpha, bounds)
    for mode, value in bias.items():
        candidates["center", mode] = lambda alpha, b=value: correct_center(three, b, alpha, bounds)
    if "feat_parts_gray_delta" in row:
        for mode in ("gray", "spectral"):
            change = row[f"feat_parts_{mode}_delta"]
            candidates["parts", mode] = lambda alpha, delta=change: adjust(three, delta, alpha, bounds)
        for i, mode in enumerate(ASPECT_MODES):
            residual = row["feat_aspect_residuals"][:, i]
            candidates["aspect", mode] = lambda alpha, d=residual: correct_aspect(three, d, alpha, bounds)
    return candidates


def fit(rows, policy):
    grids = policy["fit_grids"]
    values = {}
    for row in rows:
        for (family, mode), build in fit_candidates(row).items():
            grid = grids["boundary"] if family == "aspect" else grids[family]
            auc = [measure(build(value), row["truth"], row["bounds"])["auc"] for value in grid]
            values.setdefault((family, mode), []).append(auc)
    results = {}
    for (family, mode), aucs in values.items():
        grid = grids["boundary"] if family == "aspect" else grids[family]
        curve = np.asarray(aucs).mean(axis=0)
        results.setdefault(family, {})[mode] = dict(grid=grid, mean_auc=curve.tolist(),
                                                    selected=grid[int(np.argmax(curve))])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="HOT2020 whispers root")
    parser.add_argument("--run", type=Path, required=True, help="Full fitting run saved with --keep-features")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=POLICY)
    args = parser.parse_args()
    settings = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if settings["split"] != "fit" or settings["max_frames"] is not None or not settings["keep_features"]:
        parser.error("Use a complete fitting run with --keep-features")
    rows = []
    for sequence in load_split(args.dataset, "fit"):
        with np.load(args.run / "tracks" / f"{sequence.name}.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["ids"], sequence.ids[1:])
            np.testing.assert_array_equal(arrays["first_box"], sequence.truth[0])
            rows.append(dict(arrays, truth=sequence.truth[1:]))
    results = fit(rows, load_policy(args.policy))
    save_json(args.output, {"videos": len(rows), "curves": results})
    print(json.dumps({f: {k: v["selected"] for k, v in arms.items()} for f, arms in results.items()}, indent=2))


if __name__ == "__main__":
    main()
