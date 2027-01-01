# First-Frame Geometry Calibration for SSTtrack

This repository contains the code and per-video evaluation metrics for first-frame geometry calibration on 16-band hyperspectral video. It also contains causal four-frame motion alignment, spectral boundary refinement, and the controlled variants used to measure their contributions.

The first-frame annotation and 15 native predictions estimate the target-specific bias in width, height, and center. Each later frame uses the predicted box dimensions to apply the normalized correction. Both the size and center estimators share the same 15 first-frame evaluations. All stages refine the reported box. The upstream SSTtrack prediction maintains the search state.

## Results

| Output variant | HOT2020 test, 35 videos |
|---|---:|
| Original SSTtrack | 71.270% |
| First-frame width and height calibration | 71.644% |
| Add four-frame center alignment | 71.803% |
| Add signed 16-band boundary refinement | 71.866% |
| Add first-frame center calibration, median variant | **72.236%** |
| First-frame width, height, and center calibration alone | 72.033% |

The table reports video-mean Success AUC. SR@0.75 went from 58.837% to 62.274%. Relative to the three-module variant, the median center correction added 0.370 AUC percentage points, with a paired 95% video bootstrap interval of [0.124, 0.650]. The agreement-weighted center variant was the prespecified main variant for the center experiment. The median variant was a prespecified comparator and had a higher AUC on the HOT2020 test split. The HOT2020 test sequences had been examined during development. See [protocol and results](docs/REPRODUCIBILITY.md) and [per-video metrics](results).

## Rebuild the table

Run the following from the repository root with Python 3.10. The supplied metrics are sufficient for this step.

```bash
python -m pip install -r requirements.txt
python -m ssttrack_geometry.report
```

Use `--json-output runs/reference.json` for the intervals in machine-readable form. The optional `--figure runs/center_gain.png` requires Matplotlib.

## Run the tracker

Install PyTorch 2.1.0 and Torchvision 0.16.0 for CUDA 11.8, then install the native dependencies. Use the pinned SSTtrack checkout and the authors' epoch-22 checkpoint. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/) · [Original SSTtrack code and weights](https://github.com/YZCU/SSTtrack)

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-native.txt
git clone https://github.com/YZCU/SSTtrack.git upstream
git -C upstream checkout 3e001ba405cc1f32c4f08f013d69452a16f0d792
```

For a short check on the complete 101-frame HOT2020 sequence `car`, replace the two input paths and run the command below. Remove `--sequence car` for all 35 HOT2020 test sequences. Pass `--resume` to continue a run with the same settings. The output contains frame-aligned prediction NPZs and a per-video CSV and summary JSON.

```bash
python -m ssttrack_geometry.run --split test --dataset /path/to/HOT2020/whispers --upstream upstream --checkpoint weights/ssttrack_ep0022.pth.tar --output runs/hot2020_car --sequence car --ablations
```

See the [reproduction guide](docs/REPRODUCIBILITY.md) for the dataset layout, checkpoint conversion, CPU replay, fitting and ablation commands. For integration, the online API is `CalibratedSSTtrack(native, variant="full")` in [tracker.py](ssttrack_geometry/tracker.py).

## Source and data

The implementation map links the method, fit code, controls and results. The attribution notes identify the upstream code, weights and dataset. [Implementation map](docs/SOURCE_MAP.md) · [Attribution and availability](NOTICE.md) · [Citations](docs/references.bib)
