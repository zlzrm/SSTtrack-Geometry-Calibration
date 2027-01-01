"""Restore the inference tensors from an extracted SSTtrack epoch-22 checkpoint."""

import argparse
from collections import OrderedDict
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import torch


class TrainingMetadata:
    """Placeholder for training settings and statistics stored alongside the tensors."""


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "device"): torch.device,
            ("torch", "FloatStorage"): torch.FloatStorage,
            ("torch", "LongStorage"): torch.LongStorage,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            ("lib.train.admin.local", "EnvironmentSettings"): TrainingMetadata,
            ("lib.train.admin.settings", "Settings"): TrainingMetadata,
            ("lib.train.admin.stats", "AverageMeter"): TrainingMetadata,
            ("lib.train.admin.stats", "StatValue"): TrainingMetadata,
        }
        try:
            return allowed[module, name]
        except KeyError as error:
            raise pickle.UnpicklingError(f"Unexpected checkpoint class {module}.{name}") from error


def restore(source, target):
    data = source / "data"
    stores = sorted(data.iterdir())
    if not stores or any(not store.name.isdecimal() or not store.is_file() for store in stores):
        raise ValueError(f"Unexpected tensor storage layout in {data}")
    pickle_reader = SimpleNamespace(__name__="ssttrack_checkpoint", Unpickler=CheckpointUnpickler)
    with TemporaryDirectory(dir=target.parent) as temp:
        archive = Path(temp) / target.name
        with ZipFile(archive, "x") as handle:
            for path in (source / "data.pkl", source / "version", *stores):
                relative = path.relative_to(source).as_posix()
                handle.write(path, f"{source.name}/{relative}")
        checkpoint = torch.load(archive, map_location="cpu", pickle_module=pickle_reader)
        epoch = checkpoint.get("epoch")
        state = checkpoint["net"]
        if epoch != 22 or not isinstance(state, dict) or not state:
            raise ValueError(f"Expected an epoch-22 SSTtrack network, found epoch {epoch}")
        if not all(torch.is_tensor(value) for value in state.values()):
            raise ValueError("Network state contains a non-tensor entry.")
        restored = Path(temp) / "inference.pth.tar"
        torch.save({"net": state, "epoch": epoch}, restored)
        restored.replace(target)
    print(f"Restored {len(state)} model tensors from epoch {epoch} into {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.target.exists():
        parser.error(f"Target already exists: {args.target}")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    restore(args.source, args.target)
