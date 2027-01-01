"""Regenerate the headline table and paired intervals from released metrics."""
import argparse
from pathlib import Path

from .metrics import load_metrics, paired_metrics, save_json
from .run import MAIN_COMPARISONS, ABLATION_COMPARISONS
from .sequence import SPLITS
from .tracker import ROOT

LABELS = {
    "stock": "SSTtrack",
    "size": "First-frame width and height",
    "size_motion": "Add four-frame center alignment",
    "three": "Add spectral boundary correction",
    "full": "Add first-frame center calibration",
    "geometry": "First-frame size and center only",
}


def report(location, split):
    rows = load_metrics(location / f"{split}.csv")
    methods = {item["method"] for item in rows}
    pairs = [pair for pair in (*MAIN_COMPARISONS, *ABLATION_COMPARISONS)
             if (set(pair) <= methods)]
    return paired_metrics(rows, pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--figure", type=Path, help="Optional paired AUC gain plot (requires Matplotlib)")
    args = parser.parse_args()
    splits = args.split or ("test",)
    values = {split: report(args.results, split) for split in splits}
    print("| Method | " + " | ".join(splits) + " |")
    print("|---" * (len(values) + 1) + "|")
    for mode, label in LABELS.items():
        print("| " + label + " | " + " | ".join(f"{r['means'][mode]['auc'] * 100:.3f}%" for r in values.values()) + " |")
    for split, value in values.items():
        print(split, value["videos"], "videos", value["frames"], "scored frames")
        for control in ("stock", "three"):
            stat = value["comparisons"][f"full_minus_{control}"]["auc"]
            low, high = stat["ci95"]
            print(f"  full - {control}: {stat['change']:+.3f} pp, 95% [{low:+.3f}, {high:+.3f}]")
    if args.json_output:
        save_json(args.json_output, values)
    if args.figure:
        plot(args.results, splits, args.figure)


def plot(folder, splits, target):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, panels = plt.subplots(len(splits), 1, figsize=(7.6, 2.8 * len(splits)), squeeze=False)
    for axis, split in zip(panels[:, 0], splits):
        rows = load_metrics(folder / f"{split}.csv")
        three = {row["sequence"]: row["auc"] for row in rows if row["method"] == "three"}
        delta = np.sort([100 * (row["auc"] - three[row["sequence"]])
                         for row in rows if row["method"] == "full"])
        axis.bar(np.arange(len(delta)), delta, color=np.where(delta >= 0, "#197A79", "#A85135"))
        axis.axhline(0, color="#526675", linewidth=.8)
        axis.set(title=f"{split} ({len(delta)} videos), mean {delta.mean():+.3f} pp",
                 ylabel="AUC change (pp)", xticks=[])
    panels[-1, 0].set_xlabel("Sequences ordered by paired AUC change")
    fig.tight_layout()
    target.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(target, dpi=190)


if __name__ == "__main__":
    main()
