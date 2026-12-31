"""Single-task WiLLM baselines. Use the same input layouts as willm.py."""
import json
import math
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from willm import TASKS, features, prepare

METHODS = ("MLP", "ResNet50", "ResNet101", "RNN", "GRU", "LSTM", "BiLSTM", "Transformer")


class Baseline(nn.Module):
    """A single classifier for one task, with fixed training-split scales."""

    def __init__(self, task, method, stats):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown baseline {method}")
        self.task, self.method = task, method
        self.stats = list(map(float, stats))
        if len(self.stats) != 2 or not all(map(math.isfinite, self.stats)) or self.stats[1] <= 0:
            raise ValueError("Expected training mean and positive standard deviation")
        length, channels, classes, stride, mode = TASKS[task]
        self.shape = length // stride, channels
        # The WiFall action baseline used a single amplitude view.
        self.mode = "amplitude" if task == "WiFallact" else mode
        self.views = {"combined": 3, "centered": 2, "amplitude": 1}[self.mode]
        width = channels * self.views
        self.mask = method.startswith("ResNet") and task not in ("NTUHAR", "Xrf55", "Widar3")
        if method.startswith("ResNet"):
            from torchvision.models import resnet50, resnet101
            constructor = resnet50 if method == "ResNet50" else resnet101
            self.net = constructor(weights=None)
            self.net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
            self.net.fc = nn.Sequential(nn.Dropout(.2), nn.Linear(self.net.fc.in_features, classes))
            if self.views > 1:
                self.net.conv1 = nn.Conv2d(self.views, 64, 7, 2, 3, bias=False)
            self.net.to(memory_format=torch.channels_last)
        elif method == "MLP":
            middle = (1024 + classes) // 2
            self.net = nn.Sequential(nn.Linear(self.shape[0] * width, 1024), nn.ReLU(),
                                     nn.Linear(1024, middle), nn.ReLU(), nn.Linear(middle, classes))
        elif method == "Transformer":
            self.embedding = nn.Linear(width, 256)
            layer = nn.TransformerEncoderLayer(256, 8, dim_feedforward=1024)
            self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.fc = nn.Linear(256, classes)
        else:
            cell = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM, "BiLSTM": nn.LSTM}[method]
            self.recurrent = cell(width, 256, num_layers=2 if method == "RNN" else 1,
                                  bidirectional=method == "BiLSTM")
            if method == "BiLSTM":
                # The original constructor initialized a one-direction head before
                # replacing it. Preserve that RNG sequence for seed-42 replays.
                nn.Linear(256, classes)
            self.fc = nn.Linear(512 if method == "BiLSTM" else 256, classes)

    def forward(self, batch):
        return self.classify(prepare(self.task, batch, self.stats))

    def classify(self, x):
        """Run a batch of standardized, time-major windows after pooling."""
        if x.ndim != 3 or x.shape[1:] != self.shape:
            raise ValueError(f"Expected a batch of {self.shape} prepared windows")
        n, steps, channels = x.shape
        if self.training and self.mask:
            width = max(1, round(steps * .08))
            start = torch.randint(steps - width + 1, (n, 1), device=x.device)
            offset = torch.arange(steps, device=x.device) - start
            x = x.masked_fill(((offset >= 0) & (offset < width)).unsqueeze(-1), 0.)
        if self.training and self.task == "Widar3":
            offset = torch.randint(-3, 4, (n, 1), device=x.device)
            pos = (torch.arange(steps, device=x.device) + offset).clamp(0, steps - 1)
            x = x.gather(1, pos.unsqueeze(-1).expand_as(x))
        x = features(x, self.mode)
        if self.method.startswith("ResNet"):
            image = x.reshape(n, steps, self.views, channels).permute(0, 2, 3, 1)
            return self.net(image.contiguous(memory_format=torch.channels_last))
        if self.method == "BiLSTM":
            _, (hidden, _) = self.recurrent(x.transpose(0, 1).contiguous())
            return self.fc(torch.cat([hidden[-2], hidden[-1]], 1))
        x = x.transpose(1, 2).contiguous()
        if self.method == "MLP":
            return self.net(x.flatten(1))
        seq = x.permute(2, 0, 1)
        if self.method == "Transformer":
            return self.fc(self.encoder(self.embedding(seq))[-1])
        _, hidden = self.recurrent(seq)
        if self.method == "LSTM":
            hidden = hidden[0]
        return self.fc(hidden[-1])

    def save(self, path):
        metadata = dict(task=self.task, method=self.method, stats=json.dumps(self.stats))
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, path, metadata=metadata)

    @classmethod
    def load(cls, path):
        with safe_open(path, framework="pt") as f:
            cfg = f.metadata()
        model = cls(cfg["task"], cfg["method"], json.loads(cfg["stats"]))
        model.load_state_dict(load_file(Path(path)), strict=True)
        return model.eval()


def fit(task, method, stats, x_train, y_train, epochs=40, seed=42, report=None):
    """Train on prepared training windows only. Use a side stream on CUDA."""
    if (epochs < 1 or len(x_train) == 0 or y_train.shape != (len(x_train),)
            or y_train.device != x_train.device or y_train.dtype != torch.long
            or y_train.min() < 0 or y_train.max() >= TASKS[task][2]):
        raise ValueError("Expected aligned training windows and valid class IDs")
    torch.manual_seed(seed)
    device = x_train.device
    cuda = device.type == "cuda"
    capture = cuda and method in ("ResNet50", "ResNet101", "Transformer", "MLP")
    model = Baseline(task, method, stats).to(device).train()
    rate = torch.tensor(.0004, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=rate, fused=cuda, capturable=cuda)
    mixed = cuda and torch.cuda.is_bf16_supported()

    def update(batch, labels):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
            loss = F.cross_entropy(model.classify(batch), labels, label_smoothing=.03)
        loss.backward()
        opt.step()
        return loss.detach()

    graph = None
    steps = 0
    for epoch in range(1, epochs + 1):
        torch.manual_seed(seed + epoch)
        order = torch.randperm(len(y_train), generator=torch.Generator().manual_seed(seed + epoch))
        progress = (epoch - 1) / max(1, epochs - 1)
        lr = .0004 * (.05 + .95 * (1 + math.cos(math.pi * progress)) / 2)
        rate.fill_(lr)
        total = torch.zeros((), device=device)
        for ids in order.to(device).split(256):
            batch, labels = x_train.index_select(0, ids), y_train.index_select(0, ids)
            if capture and steps >= 4 and len(ids) == 256:
                if graph is None:
                    inputs, targets = batch.clone(), labels.clone()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        loss = update(inputs, targets)
                inputs.copy_(batch)
                targets.copy_(labels)
                graph.replay()
                total += loss * len(ids)
            else:
                total += update(batch, labels) * len(ids)
            steps += 1
        mean = total.item() / len(y_train)
        if not math.isfinite(mean):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        if report:
            report(epoch, steps, lr, mean)
    return model.eval()
