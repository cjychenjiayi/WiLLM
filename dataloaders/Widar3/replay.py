"""Rebuild WiLLM Widar3 amplitudes from Intel 5300 gesture captures.

The WiLLM source files have one transmitting and three receiving antennas.
This reader deliberately rejects different packet layouts.
"""
import argparse
import ctypes
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pywt

RECORD_BYTES = 215
FRAMES = 1000
MAD_SCALE = 1.482602218505602  # 1 / Phi^-1(0.75)


def amplitude(path):
    """Decode complete packets and restore the physical receiver order."""
    buf = Path(path).read_bytes()
    count = len(buf) // RECORD_BYTES
    if not count:
        raise ValueError(f"No complete CSI packets in {path}")
    packets = np.frombuffer(buf, dtype=np.uint8, count=count * RECORD_BYTES).reshape(count, -1)
    if (not np.all(packets[:, :3] == [0, 213, 187])
            or not np.all(packets[:, 11:13] == [3, 1])
            or not np.all(packets[:, 19:21] == [192, 0])):
        raise ValueError(f"Unexpected Intel 5300 record in {path}")

    header = packets[:, 3:23]
    # Three padding bits per subcarrier, then three signed I/Q pairs.
    bit = 3 + 51 * np.arange(30)[:, None] + 8 * np.arange(6)
    offset = 23 + bit // 8
    words = packets[:, offset].astype(np.uint16) + 256 * packets[:, offset + 1].astype(np.uint16)
    iq = (words >> (bit % 8)).astype(np.uint8).view(np.int8)
    iq = iq.reshape(count, 30, 3, 2).astype(np.float64)
    perm = (header[:, 15, None] >> np.array([0, 2, 4])) & 3
    if not np.all(np.sort(perm, axis=1) == [0, 1, 2]):
        raise ValueError(f"Invalid receive antenna assignment in {path}")
    # perm maps wire slots to physical antennas. Gathering needs its inverse.
    wire = iq[..., 0] + 1j * iq[..., 1]
    physical = np.take_along_axis(wire, perm.argsort(1)[:, None, :], axis=2)

    power = (iq * iq).sum(axis=(1, 2, 3))
    rssi = header[:, 10:13].astype(np.float64)
    rss = np.where(rssi == 0, 0, 10.0 ** (rssi / 10)).sum(axis=1)
    if np.any(power == 0) or np.any(rss == 0):
        raise ValueError(f"Zero power or missing RSSI in {path}")
    scale = 10.0 ** ((10 * np.log10(rss) - 44 - header[:, 14]) / 10) / (power / 30)
    noise = header[:, 13].view(np.int8)
    thermal = 10.0 ** (np.where(noise == -127, -92, noise).astype(np.float64) / 10)
    factor = np.sqrt(scale / (thermal + scale * 3))
    return np.abs(physical.reshape(count, 90) * factor[:, None])


def hampel(x, radius=20):
    """Filter each channel independently, with shorter windows at both edges."""
    if radius < 1 or x.ndim != 2:
        raise ValueError("Expected a positive radius and a time-by-channel matrix")
    result = x.copy()

    def clean(values, windows):
        med = np.median(windows, axis=-1)
        mad = np.median(np.abs(windows - med[..., None]), axis=-1)
        return np.where(np.abs(values - med) > 3 * (MAD_SCALE * mad), med, values)

    width = 2 * radius + 1
    if len(x) >= width:
        windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=0)
        for start in range(0, len(windows), 256):
            batch = windows[start:start + 256]
            sl = slice(start + radius, start + radius + len(batch))
            result[sl] = clean(x[sl], batch)
    for i in range(len(x)):
        if i < radius or i >= len(x) - radius:
            result[i] = clean(x[i], x[max(0, i - radius):i + radius + 1].T)
    return result


@lru_cache(maxsize=1)
def _load_filter(path):
    fn = ctypes.CDLL(str(Path(path).resolve(strict=True))).widar_hampel_20
    matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [matrix, matrix, ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn


def native_hampel(x, library):
    """Apply the optional fixed-radius filter to finite time-by-channel data."""
    if x.ndim != 2 or len(x) < 41 or max(x.shape) > 2**31 - 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix with at least 41 frames")
    src = np.require(x.T, dtype=np.float64, requirements=["C", "A"])
    dst = np.empty_like(src)
    if _load_filter(library)(src, dst, *x.shape):
        raise ValueError("Invalid input to the Widar3 Hampel filter")
    return dst.T


def wavelet(x):
    """Five-level sym6, universal soft threshold with a single noise estimate."""
    coeffs = pywt.wavedec(x.T, "sym6", level=5, mode="symmetric")
    # The MATLAB wden path selects the threshold on the full coefficient vector.
    length = sum(c.shape[-1] for c in coeffs)
    sigma = np.median(np.abs(coeffs[-1]), axis=-1, keepdims=True) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(length))
    detail = [np.sign(c) * np.maximum(np.abs(c) - threshold, 0.0) for c in coeffs[1:]]
    return pywt.waverec([coeffs[0], *detail], "sym6", mode="symmetric").T[:len(x)]


def rebuild(path, *, hampel_lib=None):
    """Return the float32 [90, 1000] amplitude row before any normalization."""
    x = amplitude(path)
    if len(x) < FRAMES:
        raise ValueError(f"Fewer than {FRAMES} complete packets in {path}")
    # Filter the complete trace before taking the first 1000 frames.
    filtered = hampel(x) if hampel_lib is None else native_hampel(x, hampel_lib)
    return np.ascontiguousarray(wavelet(filtered)[:FRAMES].T, dtype=np.float32)


def records(root):
    """Yield one path and zero-based class per retained row in packing order."""
    spec = json.loads(Path(__file__).with_name("sources.json").read_text())
    for group in spec:
        folder = root / group["date"] / group["user"]
        with os.scandir(folder) as entries:
            files = sorted(Path(p.path) for p in entries if p.name.endswith(".dat")
                           and p.stat().st_size >= FRAMES * RECORD_BYTES)
        names = "".join(p.name + "\n" for p in files)
        if (len(files) != group["count"] or
                hashlib.sha256(names.encode()).hexdigest() != group["names_sha256"]):
            raise ValueError(f"Recording list differs from the local WiLLM capture set in {folder}")
        for path in files:
            action = int(path.name.split("-")[1])
            if not 1 <= action <= len(group["action_map"]):
                raise ValueError(f"Invalid local action number in {path}")
            yield path, group["action_map"][action - 1] - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--save", type=Path, help="Write the unscaled [90, 1000] float32 sample")
    parser.add_argument("--packed", type=Path, help="Compare to a local WiLLM HDF5 file")
    parser.add_argument("--row", type=int, help="Zero-based HDF5 row paired with --packed")
    args = parser.parse_args()
    if (args.packed is None) != (args.row is None):
        parser.error("Provide --packed and --row together")
    sample = rebuild(args.capture)
    info = dict(shape=sample.shape, dtype=str(sample.dtype))
    if args.packed is not None:
        import h5py
        with h5py.File(args.packed, "r") as f:
            if not 0 <= args.row < len(f["csi"]) or f["csi"].shape[1:] != sample.shape:
                parser.error("Row or shape outside the expected HDF5 layout")
            ref = f["csi"][args.row]
            info["packed_label"] = int(f["labels"][args.row].argmax())
        delta = np.abs(sample.astype(np.float64) - ref)
        info.update(different_values=int(np.count_nonzero(delta)), max_abs=float(delta.max()))
    if args.save:
        with args.save.open("xb") as f:
            np.save(f, sample, allow_pickle=False)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
