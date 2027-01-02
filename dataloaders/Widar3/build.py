"""Pack the complete Widar3 gesture collection in WiLLM row order."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

if __package__:
    from .replay import records, rebuild
else:
    from replay import records, rebuild


SPLIT = Path(__file__).with_name("split.npz")
DIGEST = {
    "train": "c04c7850851da4300193066a3415c3dd2b5e50a61b3197a5a36d27b409ba7926",
    "test": "fcec6eb2c831c0e049b9ba6d9dd93a8affa037d265ec92c0812e82e05921df1e",
}


def partitions(events):
    with np.load(SPLIT, allow_pickle=False) as z:
        indices = {name: z[name].astype("<i8") for name in DIGEST}
    for name, ids in indices.items():
        if ids.ndim != 1 or hashlib.sha256(ids.tobytes()).hexdigest() != DIGEST[name]:
            raise ValueError(f"Unexpected {name} split")
    train, test = indices["train"], indices["test"]
    all_ids = np.concatenate((train, test))
    if (all_ids.min() < 0 or all_ids.max() >= len(events)
            or len(np.unique(all_ids)) != len(all_ids)
            or np.intersect1d(events[train], events[test]).size):
        raise ValueError("Invalid split or shared gesture event")
    return indices


def write_rows(f, rows, splits, workers, hampel_lib, *, verbose=False):
    n = len(rows)
    csi = f.create_dataset("csi", (n, 90, 1000), chunks=(min(128, n), 90, 1000), dtype="<f4")
    f["labels"] = np.eye(22, dtype="<f4")[[label for path, label in rows]]
    for name, ids in splits.items():
        f.create_dataset(f"split/{name}", data=ids)
    process = partial(rebuild, hampel_lib=hampel_lib)
    # Bound queued results and keep all HDF5 access in the parent process.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for start in range(0, n, 512):
            paths = [p for p, _ in rows[start:start + 512]]
            batch = np.empty((len(paths), 90, 1000), dtype=np.float32)
            for i, sample in enumerate(pool.map(process, paths)):
                batch[i] = sample
            if not np.isfinite(batch).all():
                raise ValueError(f"Nonfinite signal in block starting at {start}")
            csi[start:start + len(paths)] = batch
            if verbose:
                print(f"Packed {start + len(paths)}/{n}", flush=True)


def build(root, output, workers=4, hampel_lib=None, *, verbose=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("workers must be positive")
    rows = list(records(Path(root)))
    if len(rows) != 267035:
        raise ValueError("Expected the complete Widar3 recording list")
    keys = {}
    events = np.empty(len(rows), dtype=np.int64)
    for i, (path, _) in enumerate(rows):
        event = (path.parent, path.stem.rsplit("-r", 1)[0])
        events[i] = keys.setdefault(event, len(keys))
    splits = partitions(events)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the completed file without overwriting an existing dataset.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".widar-") as tmp:
        staging = Path(tmp) / "data.h5"
        with h5py.File(staging, "x") as f:
            write_rows(f, rows, splits, workers, hampel_lib, verbose=verbose)
        os.link(staging, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted gesture CSI directory")
    parser.add_argument("output", type=Path, help="New HDF5 filename")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hampel-lib", type=Path, help="Library built from hampel.cpp")
    parser.add_argument("--verbose", action="store_true", help="Report each packed block")
    build(**vars(parser.parse_args()))
