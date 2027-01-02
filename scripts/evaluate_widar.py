"""Evaluate WiLLM on the held-out Widar3 events, with an optional pooled cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np
import torch

from dataloaders.Widar3.build import DIGEST
from dataloaders.Widar3.windows import pool_rows, validate_splits
from willm import WiLLM


def windows(f, rows, stats, device, cache):
    shape = (len(rows), 100, 90)
    if cache is None:
        x = np.empty(shape, dtype=np.float32)
        pool_rows(f["csi"], rows, x, stats, device)
        return x
    cache.mkdir(exist_ok=True, parents=True)
    source = Path(f.filename).resolve()
    stat = source.stat()
    tag = ("widar3-v2", str(source), stat.st_ino, stat.st_size, stat.st_mtime_ns,
           DIGEST["test"], stats, str(device), str(torch.__version__))
    key = hashlib.sha256(json.dumps(tag).encode()).hexdigest()
    path = cache / f"test-{key}.npy"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / "test.npy"
            x = np.lib.format.open_memmap(part, mode="w+", shape=shape, dtype=np.float32)
            pool_rows(f["csi"], rows, x, stats, device)
            x.flush()
            del x
            os.replace(part, path)
    x = np.load(path, mmap_mode="c", allow_pickle=False)
    if x.shape != shape or x.dtype != np.float32:
        raise ValueError(f"Unexpected cache layout in {path}")
    return x


@torch.inference_mode()
def evaluate(model, data, device="cpu", cache=None):
    model.to(device).eval()
    with h5py.File(data, "r") as f:
        validate_splits(f)
        rows = f["split/test"][:]
        x = windows(f, rows, model.stats["Widar3"], device, cache)
        labels = f["labels"][:][rows]
    if not (np.isin(labels, [0, 1]).all() and np.all(labels.sum(1) == 1)):
        raise ValueError("Invalid test labels")
    predictions = []
    for batch in torch.from_numpy(x).split(256):
        logits = model.classify("Widar3", batch.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite model output")
        predictions.append(logits.argmax(1))
    return torch.cat(predictions).cpu().numpy(), labels.argmax(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, help="Local model directory or Hugging Face model ID")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache", type=Path, help="Directory for the 1.8 GiB pooled test inputs")
    parser.add_argument("--finetuned", action="store_true")
    args = parser.parse_args()
    variant = "Widar3" if args.finetuned else "joint"
    model = WiLLM.from_pretrained(args.model, variant)
    pred, truth = evaluate(model, args.data, args.device, args.cache)
    print(json.dumps(dict(variant=variant, test_rows=len(pred), correct=int((pred == truth).sum()),
                          accuracy=float((pred == truth).mean()))))
