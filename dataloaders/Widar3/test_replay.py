"""Run from the project root with python -m unittest discover -s dataloaders/Widar3."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pywt

if __package__:
    from . import audit, build, replay
else:
    import audit
    import build
    import replay


def record():
    """Encode one synthetic Intel 5300 packet with a cyclic antenna permutation."""
    b = bytearray(215)
    b[:3] = bytes([0, 213, 187])
    b[11:13] = bytes([3, 1])
    b[13:16] = bytes([36, 37, 38])
    b[16] = 129
    b[17] = 35
    b[18] = 1 + (2 << 2)  # wire slots carry physical antennas 1, 2, 0
    b[19] = 192
    payload = 0
    for subcarrier in range(30):
        for slot, value in enumerate([2, -3, 1]):
            payload |= (value & 255) << (51 * subcarrier + 3 + slot * 16)
    b[23:] = payload.to_bytes(192, "little")
    return bytes(b)


class ReplayTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "Optional C++ compiler unavailable")
    def test_native_hampel_matches_reference(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as folder:
            library = Path(folder) / "hampel.so"
            subprocess.run(["c++", "-O3", "-std=c++17", "-shared", "-fPIC",
                            Path(__file__).with_name("hampel.cpp"), "-o", library], check=True)
            for length in (41, 42, 1051):
                data = rng.normal(size=(length, 5))
                data[:, 1] = np.round(data[:, 1])
                data[:, 2] = 1
                data[[0, 21, -1], 2] = 5
                data[:, 3] = np.arange(length)
                np.testing.assert_array_equal(replay.native_hampel(data, library), replay.hampel(data))

    def test_packing_and_labels(self):
        import h5py
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "recording.dat"
            p.write_bytes(record() * 1000)
            packed = Path(folder) / "data.h5"
            with h5py.File(packed, "x") as f:
                build.write_rows(f, [(p, 21), (p, 0)], {"train": [1], "test": [0]}, 1, None)
            with h5py.File(packed) as f:
                np.testing.assert_array_equal(f["csi"][0], replay.rebuild(p))
                np.testing.assert_array_equal(f["labels"][:].argmax(1), [21, 0])
                self.assertEqual(f["split/train"][0], 1)
                self.assertEqual(f["split/test"][0], 0)
            with self.assertRaises(FileExistsError):
                build.build(folder, packed)

    def test_split_rejects_shared_event(self):
        events = np.arange(267035)
        split = build.partitions(events)
        self.assertEqual((len(split["train"]), len(split["test"])), (211585, 52906))
        events[split["test"][0]] = events[split["train"][0]]
        with self.assertRaisesRegex(ValueError, "shared gesture"):
            build.partitions(events)

    def test_receiver_order_and_incomplete_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "capture.dat"
            p.write_bytes(record() * 1000 + record()[:17])
            sample = replay.rebuild(p)
            self.assertEqual(sample.shape, (90, 1000))
            self.assertEqual(sample.dtype, np.float32)
            self.assertTrue(np.isfinite(sample).all())
            np.testing.assert_allclose(sample[:, 0] / sample[0, 0], np.tile([1, 2, 3], 30), rtol=1e-6)

    def test_audit_keeps_signal_and_label_counts_separate(self):
        import h5py
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "capture.dat"
            p.write_bytes(record() * 1000)
            packed = Path(folder) / "packed.h5"
            x = replay.rebuild(p)
            with h5py.File(packed, "w") as f:
                f["csi"] = np.stack([x, x])
                f["csi"][1, 0, 0] += 1
                f["labels"] = np.eye(22, dtype=np.float32)[[1, 2]]
            with patch.object(audit, "records", return_value=[(p, 0), (p, 2)]):
                result = audit.compare(folder, packed)
            self.assertEqual(result["rows"], 2)
            self.assertEqual(result["label_mismatches"], [dict(row=0, packed=1, source=0)])
            self.assertEqual(result["different_rows"], 1)
            self.assertEqual(result["different_values"], 1)

    def test_split_checks_receiver_views_and_wrong_labels(self):
        import h5py
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            packed = Path(folder) / "packed.h5"
            split = Path(folder) / "split.npz"
            with h5py.File(packed, "w") as f:
                f["csi"] = np.zeros((3, 1))
                f["labels"] = np.eye(22, dtype=np.float32)[[1, 2, 3]]
            files = [(Path("day1/user1/gesture-r1.dat"), 1),
                     (Path("day1/user1/gesture-r2.dat"), 1),
                     (Path("day2/user1/gesture-r1.dat"), 3)]
            with patch.object(audit, "records", return_value=files):
                np.savez(split, train=[0], test=[1])
                report = audit.check_labels(folder, packed, split)
                self.assertEqual(report["shared_events"], 1)
                self.assertEqual(report["retained_mismatches"], 1)
                np.savez(split, train=[0], test=[2])
                report = audit.check_labels(folder, packed, split)
                self.assertEqual(report["shared_events"], 0)
                self.assertEqual(report["retained_mismatches"], 0)
                self.assertEqual(len(report["label_mismatches"]), 1)
                np.savez(split, train=[0], test=[0])
                with self.assertRaisesRegex(ValueError, "overlapping"):
                    audit.check_labels(folder, packed, split)

    def test_short_and_malformed(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "capture.dat"
            p.write_bytes(record() * 999)
            with self.assertRaisesRegex(ValueError, "1000"):
                replay.rebuild(p)
            p.write_bytes(bytes(215))
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                replay.amplitude(p)
            bad = bytearray(record())
            bad[18] = 0
            p.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "antenna"):
                replay.amplitude(p)

    def test_hampel_endpoints_and_scale(self):
        a = np.ones((100, 2))
        a[[0, 50, 99]] = 10
        np.testing.assert_array_equal(replay.hampel(a), np.ones_like(a))
        b = np.arange(-20, 21, dtype=float)
        b[0] = 0
        # Median 1, absolute deviation median 10, one point at the threshold.
        b[20] = 1 + 3 * 1.482601 * 10
        self.assertEqual(replay.hampel(b[:, None])[20, 0], b[20])
        b[20] += 0.001
        self.assertEqual(replay.hampel(b[:, None])[20, 0], 1)

    def test_wavelet_threshold_includes_extension_coefficients(self):
        x = np.random.default_rng(3).normal(size=(1727, 2))
        x[600] += 42.0
        actual = replay.wavelet(x)
        for k in range(2):
            cs = pywt.wavedec(x[:, k], "sym6", level=5)
            length = np.concatenate(cs).size
            threshold = np.sqrt(2 * np.log(length)) * np.median(np.abs(cs[-1])) / .6745
            expected = pywt.waverec([cs[0]] + [pywt.threshold(c, threshold) for c in cs[1:]], "sym6")
            np.testing.assert_allclose(actual[:, k], expected[:len(x)], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
