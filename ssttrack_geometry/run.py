"""Run SSTtrack and the published geometry refinements or replay original boxes."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .images import read_hsi
from .metrics import atomic_write, measure, paired_metrics, save_json, save_metrics
from .native import build_tracker, first_frame_probes, provenance, sha256
from .sequence import SPLITS, load_split, replay_boxes, replay_probes
from .tracker import GeometryRefiner, POLICY, load_policy

MAIN_COMPARISONS = (
    ("size", "stock"), ("size_motion", "size"), ("three", "size_motion"),
    ("full", "three"), ("full", "stock"),
)
ABLATION_COMPARISONS = (
    ("geometry", "stock"), ("center_only", "stock"), ("size", "size_isotropic"),
    ("geometry_motion", "geometry"), ("full", "geometry_motion"), ("three", "gray_boundary"),
    ("boundary_shared_spectral", "boundary_shared_gray"), ("full", "center_single"),
    ("center_agreement", "full"), ("center_global", "three"), ("size_motion", "motion_gray"),
    ("size_motion", "motion_spectral"), ("parts_spectral", "three"),
    ("parts_spectral", "parts_gray"), ("aspect_recent_only", "three"),
)


def process(sequence, policy, native, stock_folder, probes_folder, ablations, keep_features):
    first = read_hsi(sequence.paths[0])
    first_box = sequence.truth[0]
    probes = replay_probes(probes_folder, sequence) if probes_folder else first_frame_probes(native, first, first_box)
    if stock_folder:
        stock = replay_boxes(stock_folder, sequence)
    else:
        native.initialize(first, {"init_bbox": first_box.tolist()})
    refiner = GeometryRefiner(first, first_box, probes, policy, ablations)
    boxes_by_frame, features_by_frame = [], []
    for i, path in enumerate(sequence.paths[1:]):
        image = read_hsi(path)
        native_box = stock[i] if stock_folder else native.track(image, seq_name=sequence.name)["target_bbox"]
        boxes, features = refiner.step(image, native_box)
        boxes_by_frame.append(boxes)
        if keep_features:
            features_by_frame.append(features)
    arrays = {method: np.stack([frame[method] for frame in boxes_by_frame]) for method in boxes_by_frame[0]}
    if keep_features:
        for key in features_by_frame[0]:
            arrays["feat_" + key] = np.stack([frame[key] for frame in features_by_frame])
    return dict(ids=sequence.ids[1:], first_frame_id=sequence.ids[0], first_box=first_box,
                probes=probes, bounds=refiner.bounds, **arrays)


def score(sequence, arrays, methods):
    n = int((sequence.truth[1:, 2:] > 0).all(axis=1).sum())
    return [dict(sequence=sequence.name, frames=n, method=name,
                 **measure(arrays[name], sequence.truth[1:], arrays["bounds"])) for name in methods]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="HOT2020 whispers root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, help="Path to a local clone of YZCU/SSTtrack")
    parser.add_argument("--checkpoint", type=Path, help="Epoch-22 inference checkpoint")
    parser.add_argument("--stock-tracks", type=Path, help="Optional recorded stock boxes, one TXT or NPZ per video")
    parser.add_argument("--probes", type=Path, help="Optional first-frame predictions, one NPZ per video")
    parser.add_argument("--sequence", action="append", help="Select a sequence within the fixed split, repeatable")
    parser.add_argument("--max-frames", type=int, help="Include only the first N frames, including initialization")
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--ablations", action="store_true", help="Save the additional controlled variants")
    parser.add_argument("--keep-features", action="store_true", help="Save score-independent measurement deltas for training-fit reproduction")
    parser.add_argument("--eager", action="store_true", help="Disable the optional CUDA graph")
    parser.add_argument("--strict-source", action="store_true", help="Require the original source, config and checkpoint hashes")
    parser.add_argument("--resume", action="store_true", help="Reuse completed sequences with the same run settings")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 2:
        parser.error("--max-frames must be at least two")
    if not (args.stock_tracks and args.probes) and not (args.upstream and args.checkpoint):
        parser.error("Provide --upstream and --checkpoint, or provide both --stock-tracks and --probes for CPU replay")
    return args


def main():
    args = arguments()
    cv2.setNumThreads(1)
    policy = load_policy(args.policy)
    need_model = not (args.stock_tracks and args.probes)
    identity = provenance(args.upstream.resolve(), args.checkpoint.resolve(), args.strict_source) if need_model else None
    recipe = {
        "split": args.split, "max_frames": args.max_frames,
        "policy_sha256": sha256(args.policy), "model": identity, "opencv": cv2.__version__,
        "ablations": args.ablations, "keep_features": args.keep_features, "eager": args.eager,
        "inputs": {key: str(value.resolve()) if value else None for key, value in
                   (("dataset", args.dataset), ("stock_tracks", args.stock_tracks), ("probes", args.probes))},
    }
    run_path = args.output / "run.json"
    if run_path.is_file():
        if not args.resume or json.loads(run_path.read_text(encoding="utf-8")) != recipe:
            raise ValueError("Choose a fresh output folder or resume a run with identical settings")
    else:
        save_json(run_path, recipe)
    native, rows = None, []
    for sequence in load_split(args.dataset, args.split, args.sequence, args.max_frames):
        dest = args.output / "tracks" / f"{sequence.name}.npz"
        if args.resume and dest.is_file():
            with np.load(dest, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["ids"], sequence.ids[1:])
                np.testing.assert_array_equal(saved["first_box"], sequence.truth[0])
                arrays = dict(saved)
        else:
            if need_model and native is None:
                native = build_tracker(args.upstream, args.checkpoint, graph=not args.eager)
            arrays = process(sequence, policy, native, args.stock_tracks, args.probes, args.ablations, args.keep_features)
            atomic_write(dest, lambda p: np.savez_compressed(p, **arrays))
        methods = [k for k, v in arrays.items() if not k.startswith("feat_") and v.shape == (len(sequence.ids) - 1, 4)
                   and k != "probes"]
        scores = score(sequence, arrays, methods)
        rows.extend(scores)
        print(f"{sequence.name:20} {len(sequence.ids)-1:5} predicted  AUC {scores[0]['auc']*100:6.3f}% -> "
              f"{next(r for r in scores if r['method'] == 'full')['auc']*100:6.3f}%", flush=True)
    pairs = MAIN_COMPARISONS + (ABLATION_COMPARISONS if args.ablations else ())
    save_metrics(args.output / "per_video.csv", rows)
    report = paired_metrics(rows, pairs)
    save_json(args.output / "summary.json", report)
    for mode in ("stock", "size", "size_motion", "three", "full"):
        print(f"{mode:20} {report['means'][mode]['auc']*100:7.3f}% AUC")


if __name__ == "__main__":
    main()
