"""From WiLLM main, run python /path/to/gh-pages/export_figures.py [--model DIR]."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path.cwd()))
from scripts.visualize import SAMPLE, sample, encode

assets = Path(__file__).resolve().parent / "assets"


def save(name, data):
    text = json.dumps(data, separators=(",", ":"))
    (assets / f"{name}.js").write_text(f"const {name} = {text};\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Reference joint checkpoint for token plots")
    args = parser.parse_args()
    raw = sample(SAMPLE)
    # Use the same channels and sampling stride as the NTUHAR input.
    # Smooth only for display. Keep all 250 points in every ridge.
    smooth = gaussian_filter1d(raw[:114, ::8].astype(float), sigma=2.5, axis=1)
    low, high = np.percentile(smooth, [2, 98], axis=1, keepdims=True)
    scaled = (smooth - low) / (high - low)
    save("ridges", np.rint(255 * scaled.clip(0, 1)).astype(int).tolist())
    if args.model:
        result = encode(raw, args.model)
        tokens = [*result["sequence"], result["summary"], result["classifier"]]
        # Match the README's per-panel range. Each tile represents one feature.
        # Store color indices only. The first 250 grids correspond to individual
        # time steps. The final two grids describe the full recording.
        bounds = np.percentile(np.abs(tokens), 98.2, axis=1, keepdims=True)
        values = np.clip(tokens / bounds, -1, 1)
        save("tokens", np.rint(20 * values).astype(int).tolist())


if __name__ == "__main__":
    main()
