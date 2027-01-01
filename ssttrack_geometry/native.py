"""Load the pinned upstream tracker with a user-supplied inference checkpoint."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np

from .calibration import probe_sequence
from .tracker import CONFIGS


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance(upstream, checkpoint, strict=False):
    config = upstream / "experiments/ssttrack/ssttrack-ep150-full-256.yaml"
    if not config.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("Set --upstream to the SSTtrack checkout and --checkpoint to a model file")
    command = ["git", "-c", f"safe.directory={upstream.as_posix()}", "-C", str(upstream)]
    try:
        commit = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output([*command, "diff", "--name-only", "HEAD"], text=True).strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit, dirty = None, None
    actual = dict(source_commit=commit, config_sha256=sha256(config), checkpoint_sha256=sha256(checkpoint),
                  checkout_has_tracked_changes=dirty)
    expected = json.loads((CONFIGS / "upstream.json").read_text(encoding="utf-8"))
    if strict and (dirty is not False or any(actual[key] != expected[key] for key in
                   ("source_commit", "config_sha256", "checkpoint_sha256"))):
        raise ValueError("The checkout or checkpoint differs from configs/upstream.json")
    return actual


def tracker_class():
    try:
        from lib.test.tracker.ssttrack import get_tracker_class
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("visdom"):
            raise
        # The optional dashboard is unused by the inference driver.
        visualization = ModuleType("lib.vis.visdom_cus")

        def unavailable(*args, **kwargs):
            raise RuntimeError("Install Visdom to enable the interactive debug display")

        visualization.Visdom = unavailable
        sys.modules[visualization.__name__] = visualization
        try:
            from lib.test.tracker.ssttrack import get_tracker_class
        finally:
            del sys.modules[visualization.__name__]
    return get_tracker_class()


def load_config(path):
    try:
        from lib.config.ssttrack.config import cfg, update_config_from_file
    except ImportError as error:
        if "EasyDict" not in str(error) and "easydict" not in str(error):
            raise
        from yacs.config import CfgNode

        adapter = ModuleType("easydict")
        adapter.EasyDict = CfgNode
        prior = sys.modules.get("easydict")
        sys.modules["easydict"] = adapter
        try:
            from lib.config.ssttrack.config import cfg, update_config_from_file
        finally:
            if prior is None:
                del sys.modules["easydict"]
            else:
                sys.modules["easydict"] = prior
    update_config_from_file(str(path))
    return cfg


def build_tracker(upstream, checkpoint, graph=True):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Native SSTtrack inference requires CUDA. Use saved boxes and probes for CPU replay.")
    torch.set_num_threads(1)
    # SSTtrack uses the absolute package name 'lib'.
    sys.path.insert(0, str(upstream.resolve()))
    cls = tracker_class()
    from lib.test.utils import TrackerParams

    config = upstream / "experiments/ssttrack/ssttrack-ep150-full-256.yaml"
    cfg = load_config(config)
    params = TrackerParams()
    params.cfg, params.checkpoint = cfg, str(checkpoint.resolve())
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE
    params.debug, params.save_all_boxes = 0, False
    native = cls(params, "hot2020")
    if graph:
        from .cuda_graph import GraphForward

        native.network.forward = GraphForward(native.network)
    return native


def first_frame_probes(native, image, box):
    import torch

    with torch.no_grad():
        return probe_sequence(native, image, np.asarray(box, dtype=float))["boxes"]
