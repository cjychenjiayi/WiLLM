"""Render the README figures from the designated NTU-Fi sample and benchmark timings."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/figure-data"
SAMPLE = Path("wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat")
SHA = {
    "box16.mat": "6bb11e4113427e05ce281d9e5691695f2ab32f5b7f95cda6fa7e68cb47f5646f",
    "config.json": "6fa81ba4ed6d6fdffa7e16efb37bdcb27850799b2676f020ae32796dc5c20655",
    "model.safetensors": "c72a12a4ee636c0188c59f22280c6074dcbbc905fa54068b1572a6c1fd2c5dfb",
}
mint = "#64f0d8"
muted = "#b1c6e9"


def checked(path, key):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA[key]:
        raise ValueError(f"Expected the reference {key}. Check the SHA-256 of {path}")


def sample(path):
    from scipy.io import loadmat

    checked(path, "box16.mat")
    return loadmat(path)["CSIamp"]


def trace_tokens(model, raw):
    """Capture one NTUHAR pass and verify the tensors at each module boundary."""
    import torch
    from willm import features, prepare

    task = "NTUHAR"
    batch = torch.from_numpy(raw)[None]
    seen = {}

    def cnn(module, args, output):
        seen["cnn_input"] = args[0]
        seen["sequence"] = output.transpose(1, 2)

    def summary(module, args, output):
        seen["statistics"] = args[0]
        seen["summary"] = output

    def transformer(module, args, kwargs, output):
        seen["tokens"] = kwargs["inputs_embeds"]
        seen["hidden"] = output.last_hidden_state

    def classifier(module, args):
        seen["classifier"] = args[0]

    def exact(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    with torch.inference_mode():
        with (
            model.encoders[task].register_forward_hook(cnn),
            model.summary.register_forward_hook(summary),
            model.gpt.register_forward_hook(transformer, with_kwargs=True),
            model.heads[task].register_forward_pre_hook(classifier),
        ):
            model(task, batch)

        x = prepare(task, batch, model.stats[task])
        exact(seen["cnn_input"], features(x, "centered").transpose(1, 2))
        seq = seen["sequence"]
        if seq.shape != (1, 250, 256) or seen["tokens"].shape != (1, 251, 256):
            raise ValueError("Expected 250 CNN tokens and one appended summary token")
        var, mean = torch.var_mean(seq.float(), dim=1, correction=0)
        exact(seen["statistics"], torch.cat([mean, (var + 1e-5).sqrt()], dim=1))
        exact(seen["tokens"][:, :-1], seq)
        exact(seen["tokens"][:, -1], seen["summary"])
        exact(seen["classifier"], seen["hidden"][:, -1])

    return {
        "x": x[0].numpy(),
        "sequence": seq[0].numpy(),
        "summary": seen["summary"][0].numpy(),
        "classifier": seen["classifier"][0].numpy(),
    }


def encode(raw, model_dir):
    import torch
    from willm import WiLLM

    torch.set_num_threads(1)
    for key in ("config.json", "model.safetensors"):
        checked(model_dir / key, key)
    result = trace_tokens(WiLLM.from_pretrained(model_dir), raw)
    for name, token in (
        ("CNN token 250", result["sequence"][-1]),
        ("Summary token", result["summary"]),
        ("Classifier input", result["classifier"]),
    ):
        digest = hashlib.sha256(token.astype("<f4", copy=False).tobytes()).hexdigest()
        print(name, token.shape, digest)
    return result


def start(h, title, desc):
    global lines
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {h}" width="1200" height="{h}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
        """<defs>
<linearGradient id="sky" x2="1" y2="0.45"><stop stop-color="#0a1a32"/><stop offset="1" stop-color="#10274a"/></linearGradient>
</defs>""",
        f'<rect width="1200" height="{h}" rx="18" fill="url(#sky)"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]


def tx(x, y, s, n=21, color="#f0f7ff", w=400, anchor="start", spacing=0):
    lines.append(
        f'<text x="{x}" y="{y}" font-size="{n}" fill="{color}" font-weight="{w}" letter-spacing="{spacing}" text-anchor="{anchor}">{s}</text>'
    )


def end(name):
    (folder / name).write_text("\n".join(lines + ["</g></svg>"]) + "\n")


def heat(x, y, w, h, mat, tiles=False):
    paths = defaultdict(list)
    lim = np.quantile(np.abs(mat), 0.982)
    val = np.clip(np.round(20 * mat / lim), -20, 20).astype(int)
    for j, row in enumerate(val):
        for i, v in enumerate(row):
            paths[v].append(f"M{i} {j}h1v1h-1z")
    r, c = mat.shape
    lines.append(
        f'<g transform="translate({x} {y}) scale({w/c:.6f} {h/r:.6f})" shape-rendering="crispEdges">'
    )
    for v, paths_v in sorted(paths.items()):
        color = "#" + "".join(
            f"{round(np.interp(v,[-20,-10,0,10,20],s)):02x}"
            for s in [(164, 80, 29, 44, 93), (145, 81, 55, 155, 248), (250, 167, 101, 194, 213)]
        )
        lines.append(f'<path fill="{color}" d="{"".join(paths_v)}"/>')
    if tiles:
        grid = "".join(f"M{i} 0v16M0 {i}h16" for i in range(1, 16))
        lines.append(f'<path fill="none" stroke="#102345" stroke-width=".16" d="{grid}"/>')
    lines.append("</g>")


def banner(raw):
    start(
        236,
        "WiLLM 1.0",
        "Six measured CSI amplitude traces from box16.mat. Each channel has its own vertical scale.",
    )
    tx(48, 119, "WiLLM", 96, "#ffffff", 700, spacing=-3)
    tx(381, 85, "1.0", 30, mint, 700)
    tx(52, 173, "10 tasks  ·  One shared transformer", 25, muted)
    tx(581, 35, "NTU-Fi HAR   /   box16.mat", 18, mint, 700)
    tx(1150, 35, "250 TIME STEPS", 15, muted, 700, "end", 1.6)
    for i in range(6):
        x = 584 + i * 113
        lines.append(f'<path stroke="#29466c" d="M{x} 48v170"/>')
    for i, color in enumerate(["#62f2d6", "#72e3f8", "#72caff", "#8dabff", "#b7a3ff", "#c5baff"]):
        ch = i * 19
        v = raw[ch, ::8].astype(float)
        v -= v.mean()
        y = 65 + 28 * i
        tx(565, y + 5, f"{ch:02}", 15, muted, 400, "end")
        lines.append(f'<path stroke="#2a4666" d="M584 {y}h565"/>')
        points = " ".join(
            f"{a:.2f},{b:.2f}"
            for a, b in zip(np.linspace(584, 1149, len(v)), y - 13 * v / np.abs(v).max())
        )
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" stroke-linejoin="round" points="{points}"/>'
        )
    end("willm.svg")


def inside(q):
    start(
        700,
        "Inside WiLLM · NTU-Fi HAR",
        "The upper maps show the recording and CNN sequence. Each lower grid shows one "
        "256-dimensional vector from the same forward pass on box16.mat.",
    )
    tx(40, 46, "NTU-Fi HAR   /   box16.mat", 22, mint, 700)
    tx(1158, 46, "JOINT CHECKPOINT", 17, muted, 700, "end", 2)
    lines.append('<path stroke="#375073" d="M40 70H1160M40 340H1160"/>')
    for x, title, shape in [
        (40, "CSI amplitude", "250 steps × 114 channels"),
        (640, "Temporal CNN", "250 tokens × 256 features"),
    ]:
        tx(x, 116, title, 26, "#f4f9ff", 700)
        tx(x + 520, 115, shape, 19, muted, anchor="end")

    def centered(a):
        return (a - a.mean(0)) / np.maximum(a.std(0), 1e-4)

    # Keep every time step. Only the overview maps average adjacent channels.
    heat(40, 138, 520, 170, centered(q["x"].reshape(250, 38, 3).mean(2)).T)
    heat(640, 138, 520, 170, centered(q["sequence"].reshape(250, 64, 4).mean(2)).T)
    lines.append(
        f'<path stroke="{mint}" stroke-width="3" fill="none" stroke-linecap="round" '
        'stroke-linejoin="round" d="M583 223h34m-10 -10l10 10 -10 10"/>'
    )

    # One feature per cell, with no averaging over time or features.
    for x, title, desc, vector in [
        (220, "CNN token 250", "Last time step", q["sequence"][-1]),
        (600, "Summary token", "All 250 steps · before GPT", q["summary"]),
        (980, "Classifier input", "Summary position · after GPT", q["classifier"]),
    ]:
        tx(x, 390, title, 26, "#f4f9ff", 700, "middle")
        heat(x - 100, 414, 200, 200, vector.reshape(16, 16), True)
        tx(x, 661, desc, 21, muted, 400, "middle")
    end("inside-willm.svg")


def speed():
    data = json.loads((DATA / "widar3-timings.json").read_text())
    versions = " → ".join(data["version_order"])
    caches = " → ".join(data["evaluation_order"])
    rows = [
        ("Data loading", data["loader_median_ms"], "ms", 2, mint, versions),
        ("Training step", list(map(mean, data["training_step_ms"])), "ms", 2, "#78bbff", versions),
        ("Repeated evaluation", list(map(median, data["evaluation_s"])), "s", 4, "#b5a0ff", caches),
    ]
    start(
        392,
        "Throughput example · Widar3",
        "Loading and training compare WiLLM v1.0 with v0.1. Evaluation compares pooled and block caches in v1.0.",
    )
    tx(42, 54, "Throughput example  /  Widar3", 32, "#ffffff", 700)
    tx(1156, 52, data["device"], 18, muted, 700, "end", 1.0)
    lines.append('<path d="M42 78H1156" stroke="#375073"/>')
    for i in [0, 1, 2, 3, 4, 5, 6, 7]:
        x = 394 + i * 90
        lines.append(f'<path d="M{x} 107V338" stroke="#3c5579" stroke-dasharray="3 5"/>')
        tx(x, 366, f"{i}×", 18, "#d1dff9" if i == 1 else "#9ab4d9", 400, "middle")
    for j, (name, (before, after), unit, digits, color, comparison) in enumerate(rows):
        duration = f"{before:.{digits}f} {unit} → {after:.{digits}f} {unit}"
        gain = before / after
        y = 135 + j * 87
        tx(42, y - 3, name, 24, "#f1f5ff", 700)
        tx(42, y + 24, duration, 19, muted)
        tx(42, y + 47, comparison, 16, color)
        lines.append(
            f'<rect x="394" y="{y-14}" width="630" height="28" rx="6" fill="#263d61"/><rect x="394" y="{y-14}" width="{90*gain:.2f}" height="28" rx="6" fill="{color}"/>'
        )
        tx(1158, y + 10, f"{gain:.2f}×", 31, color, 700, "end")
    lines.append('<path d="M484 104V339" stroke="#fff" stroke-width="2" stroke-opacity=".9"/>')
    end("throughput.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument(
        "--model",
        type=Path,
        help="Local reference joint checkpoint to regenerate the activation panels",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "docs/assets")
    parser.add_argument("--timings-only", action="store_true")
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    speed()
    if not args.timings_only:
        raw = sample(args.sample)
        banner(raw)
        if args.model:
            inside(encode(raw, args.model))
