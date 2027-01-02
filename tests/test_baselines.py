from importlib.util import find_spec
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from baselines.data import partitions, reference
from baselines import Baseline, METHODS, TASKS, fit
from willm import prepare


class TestBaselines(unittest.TestCase):
    def test_partitions(self):
        splits = {task: partitions(task, reference(task)) for task in TASKS}
        for task, sets in splits.items():
            self.assertEqual(
                [len(sets[p]) for p in ("train", "test")],
                [reference(task)[p] for p in ("train", "test")],
            )
            if not task.startswith("NTU"):
                self.assertEqual(len(np.intersect1d(sets["train"], sets["test"])), 0)
        for family in ("WiGesture", "WiFall"):
            for part in ("train", "test"):
                np.testing.assert_array_equal(
                    splits[family + "act"][part], splits[family + "id"][part]
                )

    def test_classifiers(self):
        x = torch.randn(2, 100, 52)
        for method in METHODS:
            if method.startswith("ResNet") and find_spec("torchvision") is None:
                continue
            with self.subTest(method=method), torch.inference_mode():
                model = Baseline("WiCount", method, [3.0, 2.0]).eval()
                scores = model(x)
                self.assertEqual(scores.shape, (2, 4))
                self.assertTrue(torch.equal(scores, model.classify((x - 3.0) / 2.0)))

    def test_widar_orientation_and_augmentation(self):
        raw = torch.randn(3, 90, 1000)
        model = Baseline("Widar3", "GRU", [0.25, 2.0]).eval()
        window = prepare("Widar3", raw, model.stats)
        self.assertEqual(window.shape, (3, 100, 90))
        with torch.inference_mode():
            self.assertTrue(torch.equal(model(raw), model.classify(window)))
            self.assertTrue(torch.equal(model(raw), model(raw)))

    def test_training_round_trip(self):
        batches = torch.randn(8, 100, 52)
        labels = torch.arange(8) % 4
        log = []
        model = fit(
            "WiCount",
            "GRU",
            [0.0, 1.0],
            batches,
            labels,
            epochs=2,
            report=lambda *row: log.append(row),
        )
        self.assertEqual([row[:2] for row in log], [(1, 1), (2, 2)])
        self.assertLess(log[-1][2], log[0][2])
        self.assertFalse(model.training)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            path = Path(tmp) / "model.safetensors"
            model.save(path)
            self.assertTrue(torch.equal(model(batches), Baseline.load(path)(batches)))
        with self.assertRaises(ValueError):
            fit("WiCount", "GRU", [0.0, 1.0], batches, labels + 4, epochs=1)
