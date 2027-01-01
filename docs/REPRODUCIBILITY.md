# Reproducing the experiments

## Inputs and evaluated splits

| Name in the code | Data source | Videos | Scored frames | Original boxes |
|---|---|---:|---:|---|
| `fit` | HOT2020 train, fitting subset | 30 | 9,532 | Native checkpoint |
| `validation` | HOT2020 train, development subset | 10 | 3,267 | Native checkpoint |
| `test` | HOT2020 whispers official test | 35 | 16,539 | Native checkpoint |

All variants use the supplied first-frame box. Later annotations are used for evaluation and for choosing strengths on the fitting videos. All frames are processed causally, including frames with absent targets. The scorer skips the first frame and annotations with absent targets. [Exact sequence lists and frame counts](../configs/splits.json)

```text
HOT2020/whispers/
  train/<sequence>/HSI/0001.png
  train/<sequence>/HSI/groundtruth_rect.txt
  test/<sequence>/HSI/0001.png
  test/<sequence>/HSI/groundtruth_rect.txt
```

The driver accepts numbered PNG files containing the single-channel 4×4 mosaic. The dimensions of boxes are in decoded cube pixels. The command uses an explicit sequence manifest to keep the sample constant across comparisons.

## Runtime and weights

The original runs used Python 3.10.19, PyTorch 2.1.0+cu118, Torchvision 0.16.0+cu118, NumPy 1.26.4 and OpenCV 4.12.0 on a GeForce RTX 4060 Laptop GPU. The requirements file uses OpenCV 4.11 to support an ordinary pip environment with NumPy 1.26. The package checks were run with the original local OpenCV 4.12 environment. OpenCV builds can affect the Lucas–Kanade measurements. [Upstream commit, config and checkpoint identifiers](../configs/upstream.json)

Use the epoch-22 checkpoint from the authors' distribution. If it was unpacked into the PyTorch archive entries `data.pkl`, `data/` and `version`, convert it to an inference-only checkpoint with the command below. The conversion is for the extracted epoch-22 release. Checkpoint serialization can affect the byte hash, so use `--strict-source` when reproducing from the exact archived file. Runtime records include observed commit and hashes.

```bash
python -m ssttrack_geometry.restore_checkpoint /path/to/extracted/ssttrack_ep0022 weights/ssttrack_ep0022.pth.tar
```

The upstream tracker uses CUDA. `--eager` disables CUDA graph capture to help run on different compatible hosts. Reference predictions can also be replayed on CPU with the same image data and saved first-frame predictions. Supply `--stock-tracks` and `--probes` together. A previous run's `tracks/` directory supplies both.

## Fit and ablate

The fitting and evaluation commands use separate output folders. In fitting, each grid includes zero and selects the smallest maximum-AUC strength. The fit script uses cached feature measurements gathered with the frozen upstream stages.

```bash
python -m ssttrack_geometry.run --split fit --dataset /path/to/HOT2020/whispers --upstream upstream --checkpoint weights/ssttrack_ep0022.pth.tar --output runs/fit --keep-features --ablations
python -m ssttrack_geometry.fit --dataset /path/to/HOT2020/whispers --run runs/fit --output runs/fitting_curves.json
python -m ssttrack_geometry.controls --fit-run runs/fit --hot2020 /path/to/HOT2020/whispers --target-run runs/hot2020_test --target-data /path/to/HOT2020/whispers --split test --output runs/controls
```

The last command expects a completed 35-video test run at `runs/hot2020_test`. It repeats the single-probe, shared-offset and mismatched-video controls at the frozen center strength. The tracker invocation with `--ablations` saves the geometry-only result, equal-area size control, motion-only and single-stream flow controls, matched gray and direction-free boundary controls, center-estimation variants, interior spectral patches and aspect memory. [Output names and source files](SOURCE_MAP.md) · [Fitting records](../configs/fitting_records.json)

## Evaluation

Boxes use xywh coordinates. Success AUC is the average success rate over the 21 IoU thresholds from 0 through 1 in steps of 0.05. Equal weight is given to each sequence. SR@0.75 is the fraction of scored frames with IoU at least 0.75. DP@20 is the fraction with center error at most 20 decoded pixels. The paired 95% interval uses 20,000 sequence-resampling draws. AUC differences are reported in percentage points. [Scoring implementation](../ssttrack_geometry/metrics.py)

The archived verification covers 75 HOT2020 sequences and 29,338 scored frames. The complete HOT2020 `car` sequence was rerun with GPU inference. Two development clips were replayed from their image mosaics and archived native boxes. [Release verification](../results/release_verification.json)
