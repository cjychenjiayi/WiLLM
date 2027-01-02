"""Offline tests with synthetic inputs and temporary weights."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from dataloaders.Widar3.build import SPLIT
from dataloaders.Widar3.windows import pool_rows, validate_splits
from scripts.visualize import trace_tokens
from willm import TASKS, WiLLM, prepare


class InferenceTests(unittest.TestCase):
    def test_widar_rejects_reordered_train_or_test_indices(self):
        # The split check reads only dataset shapes and the two index arrays.
        data = {"csi": SimpleNamespace(shape=(267035, 90, 1000)),
                "labels": SimpleNamespace(shape=(267035, 22))}
        with np.load(SPLIT) as splits:
            for part in ("train", "test"):
                data[f"split/{part}"] = splits[part]
        validate_splits(data)
        for part in ("train", "test"):
            key = f"split/{part}"
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, part):
                validate_splits({**data, key: data[key][::-1]})

    def test_widar_axes_and_split_order(self):
        raw = np.arange(4 * 90 * 1000, dtype=np.float32).reshape(4, 90, 1000)
        raw[0] = np.nan
        rows = np.array([3, 1])
        output = np.empty((2, 100, 90), np.float32)
        pool_rows(raw, rows, output, [2., 3.], "cpu")
        expected = (((raw[rows] - 14.1664) / 4.5278 - 2.) / 3.)
        expected = expected.reshape(2, 90, 100, 10).mean(-1).transpose(0, 2, 1)
        np.testing.assert_allclose(output, expected, rtol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is optional")
    def test_cuda_fixed_scale_matches_numpy_before_pooling(self):
        raw = np.random.default_rng(7).uniform(0, 32, (4, 90, 1000)).astype(np.float32)
        scaled = (raw - np.float32(14.1664)) / np.float32(4.5278)
        expected = torch.from_numpy(scaled).cuda().transpose(1, 2).reshape(4, 100, 10, 90).mean(2)
        actual = prepare("Widar3", torch.from_numpy(raw).cuda(), [0., 1.])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_ntu_subsampling(self):
        x = torch.arange(342 * 2000, dtype=torch.float64).reshape(1, 342, 2000)
        batch = prepare("NTUHAR", x, [1., 2.])
        self.assertEqual(batch.shape, (1, 250, 114))
        value = ((x[0, 113, 1992] - 42.3199) / 4.9802).float()
        torch.testing.assert_close(batch[0, -1, -1], (value - 1.) / 2.)

    def test_ntu_figure_traces_the_actual_head_input(self):
        cfg = dict(format="willm-1.0", variant="NTUHAR",
                   scalers={"NTUHAR": [0., 1.]}, labels={"NTUHAR": list(range(6))})
        model = WiLLM(cfg).eval()
        raw = np.random.default_rng(4).normal(42, 5, (342, 2000))
        trace = trace_tokens(model, raw)
        self.assertEqual(trace["sequence"].shape, (250, 256))
        self.assertEqual(trace["summary"].shape, (256,))
        self.assertEqual(trace["classifier"].shape, (256,))

        # A different vector of the right size must fail the provenance check.
        def wrong_vector(module, args):
            return (args[0] + 1,)

        with model.heads["NTUHAR"].register_forward_pre_hook(wrong_vector):
            with self.assertRaises(AssertionError):
                trace_tokens(model, raw)

    @torch.inference_mode()
    def test_safetensors_roundtrip(self):
        config = dict(format="willm-1.0", variant="Widar3",
                      scalers={"Widar3": [0., 1.]}, labels={"Widar3": list(range(22))})
        model = WiLLM(config).eval()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "Widar3"
            path.mkdir()
            (path / "config.json").write_text(json.dumps(config))
            save_file(model.state_dict(), path / "model.safetensors")
            loaded = WiLLM.from_pretrained(root, "Widar3")
            x = torch.randn(2, 90, 1000)
            logits = loaded("Widar3", x)
            self.assertEqual(logits.shape, (2, TASKS["Widar3"][2]))
            torch.testing.assert_close(model("Widar3", x), logits)
            with self.assertRaises(ValueError):
                loaded("RFNet", x)
            with self.assertRaises(ValueError):
                loaded("Widar3", x.transpose(1, 2))


if __name__ == "__main__":
    unittest.main()
