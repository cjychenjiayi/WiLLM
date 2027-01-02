"""Train independent classifiers or evaluate their final checkpoints on held-out rows."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch

from .data import load_partition, pack_xrf55
from .models import Baseline, fit, METHODS, TASKS


def train(task, method, train_data, folder, *, verbose=False):
    x, y, stats = train_data
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.safetensors"
    if path.exists():
        raise FileExistsError(f"{path} exists. Select a new output directory.")
    with (folder / "epochs.jsonl").open("w") as stream:
        start = time.monotonic()

        def record(epoch, steps, lr, mean):
            row = dict(epoch=epoch, steps=steps, lr=lr, loss=mean, seconds=time.monotonic() - start)
            print(json.dumps(row), file=stream, flush=True)
            if verbose:
                print(f"{task} {method} · epoch {epoch} · loss {mean:.4f}", flush=True)

        model = fit(task, method, stats, x, y, report=record)
    temporary = folder / "model.tmp"
    model.save(temporary)
    loaded = Baseline.load(temporary).to(x.device)
    with torch.inference_mode():
        if not torch.equal(model.classify(x[:128]), loaded.classify(x[:128])):
            raise RuntimeError("Checkpoint round trip changed outputs")
    temporary.replace(path)
    print(f"Saved {path}", flush=True)


@torch.inference_mode()
def evaluate(task, method, test_data, folder):
    x, y, stats = test_data
    model = Baseline.load(folder / "model.safetensors").to(x.device)
    if (model.task, model.method, model.stats) != (task, method, stats):
        raise ValueError("Checkpoint task, method or training scales differ")
    logits = torch.cat([model.classify(batch) for batch in x.split(256)])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite outputs")
    pred = logits.argmax(1)
    print(task, method, f"{int((pred == y).sum())}/{len(y)} correct", flush=True)
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate", "pack-xrf55"])
    parser.add_argument("--tasks", choices=list(TASKS), nargs="+", default=list(TASKS))
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--root", type=Path, default=Path("wifi_data"))
    parser.add_argument("--source", type=Path, help="XRF55 folder containing Scene1 through Scene4")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/baselines"))
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--verbose", action="store_true", help="Print training loss after each epoch")
    args = parser.parse_args()
    if args.action == "pack-xrf55":
        if args.source is None:
            parser.error("pack-xrf55 requires --source")
        return pack_xrf55(args.source, args.root)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda" and args.action == "train" and not torch.cuda.is_bf16_supported():
        parser.error(
            "The reference training run requires a BF16-capable GPU. Use --device cpu for FP32."
        )
    part = "train" if args.action == "train" else "test"
    with torch.cuda.stream(torch.cuda.Stream()) if device.type == "cuda" else nullcontext():
        for task in args.tasks:
            data = load_partition(task, part, args.root, device)
            for method in args.methods:
                folder = args.output / task / method
                if args.action == "train":
                    train(task, method, data, folder, verbose=args.verbose)
                else:
                    evaluate(task, method, data, folder)
            del data


if __name__ == "__main__":
    main()
