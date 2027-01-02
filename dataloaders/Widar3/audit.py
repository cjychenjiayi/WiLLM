"""Compare reconstructed gesture amplitudes and filename labels to local Widar3 HDF5."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import islice
import json
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .replay import rebuild, records
else:
    from replay import rebuild, records


def scaled(x):
    return (x - np.float32(14.1664)) / np.float32(4.5278)


def check_labels(root, packed, split=None):
    """Verify packed labels without reading CSI. Optionally check a split NPZ."""
    with h5py.File(packed, "r") as f:
        y = f["labels"][:]
        n = len(f["csi"])
    if (not n or y.shape != (n, 22) or not np.isin(y, [0, 1]).all()
            or not np.all(y.sum(1) == 1)):
        raise ValueError("Expected one 22-way one-hot label for each CSI row")

    assignment = np.zeros(n, dtype=np.uint8)
    if split is not None:
        with np.load(split, allow_pickle=False) as parts:
            for code, key in enumerate(("train", "test"), 1):
                ids = parts[key]
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size
                        or ids.min() < 0 or ids.max() >= n or len(np.unique(ids)) != len(ids)
                        or assignment[ids].any()):
                    raise ValueError(f"Invalid or overlapping {key} indices")
                assignment[ids] = code

    events = {1: set(), 2: set()}
    errors = []
    for j, ((path, source), stored) in enumerate(zip(records(root), y.argmax(1), strict=True)):
        code = int(assignment[j])
        if code:
            # All receiver views of one gesture share the prefix before "-r".
            events[code].add((path.parent, path.stem.rsplit("-r", 1)[0]))
        if source != stored:
            errors.append(dict(row=j, packed=int(stored), source=source))
    result = dict(rows=n, label_mismatches=errors)
    if split is not None:
        result.update(train_events=len(events[1]), test_events=len(events[2]),
                      shared_events=len(events[1] & events[2]),
                      retained_mismatches=sum(int(assignment[e["row"]] != 0) for e in errors))
    return result


def compare(root, packed, workers=1, limit=None, hampel_lib=None):
    """Read consecutive packed blocks, preserving source order across workers."""
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("workers and limit must be positive")
    filenames = iter(records(root))
    result = dict(rows=0, different_rows=0, different_values=0, max_abs=0.0, label_mismatches=[])
    process = partial(rebuild, hampel_lib=hampel_lib)
    # Keep the HDF5 handle exclusive to the reader process.
    with h5py.File(packed, "r") as f, ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        data = f["csi"]
        labels = f["labels"]
        if (data.shape[1:] != (90, 1000) or data.dtype != np.float32
                or labels.shape != (len(data), 22) or len(data) == 0):
            raise ValueError("Expected packed float32 amplitudes and 22 one-hot classes")
        if limit is not None and limit > len(data):
            raise ValueError("Requested more rows than the packed file contains")
        block = data.chunks[0] if data.chunks else 256
        n = limit or len(data)
        for begin in range(0, n, block):
            end = min(begin + block, n)
            rows = list(islice(filenames, end - begin))
            if len(rows) != end - begin:
                raise ValueError("Packed file has more rows than source recordings")
            x = data[begin:end]
            y = labels[begin:end]
            if not (np.isfinite(x).all() and np.isin(y, [0, 1]).all() and np.all(y.sum(1) == 1)):
                raise ValueError(f"Bad amplitudes or non-one-hot labels at block {begin}")
            # Bound the number of queued wavelet results even for large HDF5 chunks.
            for start in range(0, len(rows), 128):
                part = rows[start:start + 128]
                samples = pool.map(process, [p for p, _ in part])
                for j, (sample, (_, label)) in enumerate(zip(samples, part, strict=True), start):
                    if not np.isfinite(sample).all():
                        raise ValueError(f"Nonfinite reconstructed row {begin + j}")
                    diff = np.abs(scaled(sample) - scaled(x[j]))
                    count = int(np.count_nonzero(diff))
                    result["rows"] += 1
                    result["different_rows"] += int(count > 0)
                    result["different_values"] += count
                    result["max_abs"] = max(result["max_abs"], float(diff.max()))
                    stored = int(y[j].argmax())
                    if stored != label:
                        result["label_mismatches"].append(
                            dict(row=begin + j, packed=stored, source=label))
        if limit is None and next(filenames, None) is not None:
            raise ValueError("Source recordings outnumber packed rows")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--hampel-lib", type=Path, help="Optional local library compiled from hampel.cpp")
    parser.add_argument("--labels-only", action="store_true", help="Check all labels without reading CSI")
    parser.add_argument("--split", type=Path, help="Optional train/test NPZ for --labels-only")
    args = parser.parse_args()
    if args.labels_only:
        if args.limit is not None or args.hampel_lib is not None:
            parser.error("--labels-only checks the full label vector without filtering")
        report = check_labels(args.root, args.packed, args.split)
    else:
        if args.split:
            parser.error("--split requires --labels-only")
        report = compare(args.root, args.packed, args.workers, args.limit, args.hampel_lib)
    print(json.dumps(report, indent=2))
