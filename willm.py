"""WiLLM 1.0 inference for ten WiFi CSI tasks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2Model

# Number of time steps, channels, classes, temporal pooling width, feature mode.
TASKS = {
    "RFNet": (512, 60, 6, 4, "amplitude"),
    "Xrf55": (1000, 270, 55, 5, "centered"),
    "NTUHumanID": (250, 114, 14, 1, "amplitude"),
    "NTUHAR": (250, 114, 6, 1, "centered"),
    "WiCount": (100, 52, 4, 1, "amplitude"),
    "WiFallact": (100, 52, 5, 1, "centered"),
    "WiGestureact": (100, 52, 6, 1, "amplitude"),
    "WiFallid": (100, 52, 10, 1, "amplitude"),
    "WiGestureid": (100, 52, 8, 1, "amplitude"),
    "Widar3": (1000, 90, 22, 10, "combined"),
}


def features(x, mode):
    if mode == "amplitude":
        return x

    def standardize(a):
        centered = a - a.mean(1, keepdim=True)
        return centered * centered.square().mean(1, keepdim=True).clamp_min(1e-8).rsqrt()

    z = standardize(x)
    if mode == "centered":
        return torch.cat([x, z], 2)
    delta = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))
    return torch.cat([x, z, standardize(delta)], 2)


def prepare(task, x, stats):
    """Turn a batch of source amplitudes into standardized time-major windows."""
    length, channels, _, stride, _ = TASKS[task]
    if task.startswith("NTU"):
        if x.ndim != 3 or x.shape[1:] != (342, 2000):
            raise ValueError("Expected NTU CSIamp of shape [batch, 342, 2000]")
        x = ((x[:, :114, ::8] - 42.3199) / 4.9802).float()
    else:
        x = x.float()
    if task == "Widar3":
        # Use float32 division as in the original NumPy HDF5 reader. A Python
        # scalar divisor can trigger reciprocal multiplication on CUDA.
        x = (x - 14.1664) / x.new_tensor(4.5278)
    channels_first = task.startswith("NTU") or task in ("Widar3", "Xrf55")
    expected = (channels, length) if channels_first else (length, channels)
    if x.ndim != 3 or x.shape[1:] != expected:
        raise ValueError(f"{task} expects a batch of {expected} arrays")
    mean, std = stats
    x = (x - mean) / std
    if channels_first:
        x = x.transpose(1, 2)
    if stride > 1:
        x = x.reshape(len(x), length // stride, stride, channels).mean(2)
    return x.contiguous()


class WiLLM(nn.Module):
    """The joint checkpoint shares a GPT-style transformer across all tasks."""

    def __init__(self, config):
        super().__init__()
        if config["format"] != "willm-1.0":
            raise ValueError("Expected a WiLLM 1.0 checkpoint")
        self.stats = config["scalers"]
        self.labels = config["labels"]
        self.gpt = GPT2Model(GPT2Config(n_positions=1024, n_embd=256, n_layer=4,
                                        n_head=4, n_inner=256, vocab_size=1, use_cache=False))
        # CSI enters as continuous embeddings. No vocabulary lookup is needed.
        self.gpt.wte = None
        self.summary = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256))
        self.encoders = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        for task in self.stats:
            _, channels, classes, _, mode = TASKS[task]
            width = channels * {"amplitude": 1, "centered": 2, "combined": 3}[mode]
            self.encoders[task] = nn.Sequential(
                nn.Conv1d(width, 256, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(256),
                nn.Conv1d(256, 256, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(256),
            )
            self.heads[task] = nn.Linear(256, classes)

    def classify(self, task, windows):
        """Classify already standardized and pooled [batch, time, channel] windows."""
        t, c, _, stride, mode = TASKS[task]
        if windows.ndim != 3 or windows.shape[1:] != (t // stride, c):
            raise ValueError(f"Expected [{t // stride}, {c}] windows for {task}")
        x = features(windows, mode)
        seq = self.encoders[task](x.transpose(1, 2)).transpose(1, 2)
        var, mu = torch.var_mean(seq.float(), dim=1, correction=0)
        token = self.summary(torch.cat([mu, (var + 1e-5).sqrt()], dim=1))
        full = torch.cat([seq, token[:, None].to(seq.dtype)], dim=1)
        h = self.gpt(inputs_embeds=full, use_cache=False).last_hidden_state
        return self.heads[task](h[:, -1].contiguous())

    def forward(self, task, batch):
        """Return logits for the source arrays in the input table."""
        if task not in self.stats:
            raise ValueError(f"{task} is unavailable in this checkpoint")
        return self.classify(task, prepare(task, batch, self.stats[task]))

    @classmethod
    def from_pretrained(cls, source, variant="joint", revision=None):
        """Load from a directory or Hub model ID. No remote Python is executed."""
        if variant != "joint" and variant not in TASKS:
            raise ValueError(f"Unknown checkpoint {variant}")
        subdir = "" if variant == "joint" else f"{variant}/"
        root = Path(source)
        if not root.is_dir():
            from huggingface_hub import snapshot_download
            root = Path(snapshot_download(str(source), revision=revision, allow_patterns=[
                subdir + "model.safetensors", subdir + "config.json"]))
        folder = root / subdir
        config = json.loads((folder / "config.json").read_text())
        if (config["variant"] != variant or
                set(config["scalers"]) != (set(TASKS) if variant == "joint" else {variant})):
            raise ValueError("Checkpoint variant and task configuration disagree")
        model = cls(config)
        model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
        return model.eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model directory or Hugging Face model ID")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--finetuned", action="store_true", help="Load the selected task's adapted model")
    parser.add_argument("--input", type=Path, required=True, help="One .npy example or an NTU CSIamp .mat")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.input.suffix == ".mat" and args.task.startswith("NTU"):
        from scipy.io import loadmat
        array = loadmat(args.input, variable_names=["CSIamp"])["CSIamp"]
    else:
        array = np.load(args.input, allow_pickle=False)
    if array.ndim != 2 or not np.isfinite(array).all() or np.iscomplexobj(array):
        parser.error("Expected one finite, real-valued CSI matrix")
    variant = args.task if args.finetuned else "joint"
    model = WiLLM.from_pretrained(args.model, variant).to(args.device)
    logits = model(args.task, torch.as_tensor(array, device=args.device)[None])
    index = int(logits.argmax(1).item())
    print(json.dumps(dict(task=args.task, variant=variant, class_id=index,
                          label=model.labels[args.task][index])))


if __name__ == "__main__":
    main()
