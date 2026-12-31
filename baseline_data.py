"""Read the fixed WiLLM baseline partitions and check each against the reference run."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
import torch

from evaluate_widar import pool_test, test_rows
from willm import TASKS

PROTOCOL = Path(__file__).resolve().parent / "baseline_protocol"


def reference(task):
    return json.loads((PROTOCOL / "protocol.json").read_text())[task]


def check_hash(array, expected, name):
    if hashlib.sha256(np.ascontiguousarray(array)).hexdigest() != expected:
        raise ValueError(
            f"{name} differs from the reference split. Check file order and preprocessing."
        )


def partitions(task, cfg):
    """Return row IDs. NTU rows are local to separate train_amp and test_amp folders."""
    size = cfg["train"] + cfg["test"]
    if task.startswith("NTU"):
        pair = [np.arange(cfg[key]) for key in ("train", "test")]
    elif task.startswith("WiFall"):
        with np.load(PROTOCOL / "wifall.npz") as z:
            pair = z["train"], z["test"]
            groups = z["group"]
        if np.intersect1d(groups[pair[0]], groups[pair[1]]).size:
            raise ValueError("WiFall frame groups overlap")
    elif task == "Xrf55":
        ids = torch.randperm(size, generator=torch.Generator().manual_seed(42)).numpy()
        pair = ids[: cfg["train"]], ids[cfg["train"] :]
    elif task == "Widar3":
        with np.load(PROTOCOL.parent / "dataloaders/Widar3/split.npz") as z:
            pair = z["train"], z["test"]
    else:
        # Same ordering as a random_state=42 ShuffleSplit with the test rows first.
        ids = np.random.RandomState(42).permutation(size)
        pair = ids[cfg["test"] :], ids[: cfg["test"]]
    if not task.startswith("NTU") and len(np.unique(np.concatenate(pair))) != size:
        raise ValueError("Duplicate or missing split rows")
    for part, rows in zip(("train", "test"), pair):
        check_hash(rows.astype("<i8"), cfg["split"][part], f"{task} {part} IDs")
    return dict(zip(("train", "test"), pair))


def read_ntu(task, root, part, cfg):
    path = root / ("NTU-Fi_HAR" if task == "NTUHAR" else "NTU-Fi-HumanID") / (part + "_amp")
    files = sorted(path.glob("*/*.mat"))
    mapping = cfg["split"]["labels"]
    if len(files) != cfg[part] or set(mapping) != {p.parent.name for p in files}:
        raise ValueError(f"Check MATLAB files in {path}")
    x = np.empty((len(files), 114, 250), np.float32)
    for i, file in enumerate(files):
        a = loadmat(file, variable_names=["CSIamp"])["CSIamp"]
        if a.shape != (342, 2000):
            raise ValueError(f"Unexpected CSIamp shape in {file}")
        x[i] = (a[:114, ::8] - 42.3199) / 4.9802
    return x, np.array([mapping[p.parent.name] for p in files])


def read_arrays(task, root):
    if task == "RFNet":
        x, y = [
            torch.load(
                root / "RF-Net" / f"{key}_100_scenarios.pth", weights_only=True, map_location="cpu"
            )
            for key in ("X", "Y")
        ]
        y = y.reshape(-1, 6)
        if not ((y == 0) | (y == 1)).all() or not (y.sum(1) == 1).all():
            raise ValueError("Expected one-hot RFNet labels")
        return x.reshape(-1, 512, 60).numpy(), y.argmax(1).numpy()
    if task == "Xrf55":
        folder = root / "xrf55_all"
        y = np.load(folder / "xrf55_labels.npy")
        x = np.memmap(folder / "xrf55_data.mmap", mode="r", dtype="<f4", shape=(22000, 270, 1000))
        return x, y
    family = task.removesuffix("act").removesuffix("id")
    folder = root / "AI_RAN_Datasets" / family
    x = np.load(folder / "magnitude_linear.npy", mmap_mode="r")
    y = np.load(folder / ("action.npy" if task.endswith("act") else "people.npy"))
    return x, y


def pack_xrf55(source, root):
    """Reconstruct the packed WiFi arrays in reference order using scene and file IDs."""
    folder = root / "xrf55_all"
    folder.mkdir(parents=True, exist_ok=True)
    data, labels = folder / "xrf55_data.mmap", folder / "xrf55_labels.npy"
    if data.exists() or labels.exists():
        raise FileExistsError("Choose a new root or use the existing packed files")
    with np.load(PROTOCOL / "xrf55.npz") as z:
        order = z["order"]
    if order.shape != (22000, 4) or len(np.unique(order, axis=0)) != len(order):
        raise ValueError("Unexpected XRF55 order")
    import tempfile

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / data.name
        with path.open("wb") as f:
            for scene, user, action, trial in order:
                file = (
                    source
                    / f"Scene{scene}"
                    / f"Scene{scene}"
                    / "WiFi"
                    / f"{user:02}_{action:02}_{trial:02}.npy"
                )
                signal = np.load(file)
                if signal.size != 270000 or not np.isfinite(signal).all():
                    raise ValueError(f"Invalid signal in {file}")
                signal.astype("<f4").tofile(f)
        np.save(Path(tmp) / labels.name, order[:, 2].astype("<i8") - 1)
        path.rename(data)
        (Path(tmp) / labels.name).rename(labels)


def load_partition(task, part, root, device):
    """Stage one split. Scales were fitted on training rows before temporal pooling."""
    cfg = reference(task)
    rows = partitions(task, cfg)[part]
    mean, std = cfg["stats"]
    length, channels, classes, stride, _ = TASKS[task]
    if task == "Widar3":
        with h5py.File(root / "widar3-v1.h5", "r") as f:
            test_rows(f)  # Verifies both stored row hashes.
            y = f["labels"][:][rows]
            if not np.isin(y, [0, 1]).all() or not (y.sum(1) == 1).all():
                raise ValueError("Expected one-hot Widar3 labels")
            y = y.argmax(1)
            x = np.empty((len(rows), 100, 90), dtype=np.float32)
            pool_test(f["csi"], rows, x, cfg["stats"], device)
            windows = torch.from_numpy(x).to(device)
    else:
        if task.startswith("NTU"):
            x, y = read_ntu(task, root, part, cfg)
        else:
            x, y = read_arrays(task, root)
            if len(x) != len(y) or len(x) != cfg["train"] + cfg["test"]:
                raise ValueError(f"Unexpected {task} row count")
        y = y[rows]
        windows = torch.empty((len(rows), length // stride, channels), device=device)
        digest = hashlib.sha256()
        for start in range(0, len(rows), 256):
            batch = np.ascontiguousarray(x[rows[start : start + 256]], dtype="<f4")
            digest.update(batch)
            v = (torch.from_numpy(batch).to(device) - mean) / std
            if task.startswith("NTU") or task == "Xrf55":
                v = v.transpose(1, 2)
            if stride > 1:
                v = v.reshape(len(v), length // stride, stride, channels).mean(2)
            windows[start : start + len(v)] = v
        if digest.hexdigest() != cfg["hashes"][part]["x"]:
            raise ValueError(f"{task} {part} signals differ. Check row order and preprocessing.")
    y = np.asarray(y, dtype="<i8").reshape(-1)
    check_hash(y, cfg["hashes"][part]["y"], f"{task} {part} labels")
    if (
        len(y) != len(windows)
        or y.min() < 0
        or y.max() >= classes
        or not torch.isfinite(windows).all()
    ):
        raise ValueError("Invalid signals or class IDs")
    return windows, torch.from_numpy(y).to(device), cfg["stats"]
