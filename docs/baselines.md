# Reproducing the single-task baselines

[Home](../README.md) · [Hugging Face checkpoints](https://huggingface.co/cjy14741/WiLLM-1.0-Baselines) · [Datasets](../DATASETS.md) · [Training script](../baselines/__main__.py) · [Architectures](../baselines/models.py) · [Input checks](../baselines/data.py)

WiLLM 1.0 includes training code for eight architectures and checkpoints for five. Each run starts from random initialization and uses one task’s training split.

## Download a checkpoint

[WiLLM 1.0 Baselines on Hugging Face](https://huggingface.co/cjy14741/WiLLM-1.0-Baselines/tree/main) contains 50 final checkpoints. Each task folder contains RNN, GRU, LSTM, BiLSTM and Transformer weights. You can train MLP, ResNet50 and ResNet101 with the same scripts.

Install the [dependencies](../baselines/requirements.txt) from the repository root. We used Python 3.12, PyTorch 2.10.0 and torchvision 0.25.0.

```bash
python -m pip install -r baselines/requirements.txt
```

Download the [NTUHAR GRU checkpoint](https://huggingface.co/cjy14741/WiLLM-1.0-Baselines/tree/main/NTUHAR/GRU).

```bash
hf download cjy14741/WiLLM-1.0-Baselines NTUHAR/GRU/model.safetensors --local-dir checkpoints/baselines
```

Follow the [single-recording example](#classify-one-recording) below or run the held-out evaluation after [preparing NTU-Fi HAR](../dataloaders/NTU_Datasets/HAR/README.md).

```bash
python -m baselines evaluate --tasks NTUHAR --methods GRU
```

To download and verify the full set, use the following commands. The [training record](../baseline_protocol/training.csv) also lists each checkpoint's SHA-256 digest.

```bash
hf download cjy14741/WiLLM-1.0-Baselines --include '*.safetensors' --include SHA256SUMS --local-dir checkpoints/baselines
(cd checkpoints/baselines && sha256sum -c SHA256SUMS)
```

## Train one model

Keep the supplied [NTU-Fi HAR](../dataloaders/NTU_Datasets/HAR/README.md) directory layout. The first command trains on the training split. The second evaluates the final checkpoint on the test split.

```bash
python -m baselines train --tasks NTUHAR --methods GRU --output checkpoints/retrained
python -m baselines evaluate --tasks NTUHAR --methods GRU --output checkpoints/retrained
```

Training saves `model.safetensors` and the per-epoch loss and learning rate in `epochs.jsonl` under `checkpoints/retrained/NTUHAR/GRU/`. Add `--verbose` for per-epoch console output. Choose a new `--output` directory for each run.

## Classify one recording

The example uses the downloaded checkpoint. To run your own trained model, replace `checkpoints/baselines` with `checkpoints/retrained`.

```py
from scipy.io import loadmat
import torch
from baselines import Baseline

model = Baseline.load("checkpoints/baselines/NTUHAR/GRU/model.safetensors")
raw = loadmat("wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat")["CSIamp"]
with torch.inference_mode():
    logits = model(torch.from_numpy(raw)[None])
    class_id = logits.argmax(1).item()
```

## Run the full set

After preparing all eight data sources, omit the task and method filters for the full set. You can also assign disjoint lists of tasks or methods to separate GPUs with `CUDA_VISIBLE_DEVICES`. Each classifier trains on one GPU. The reference hardware was the NVIDIA RTX 6000D. The loader stages a whole partition on the selected device. The Widar3 training inputs alone require about 7.1 GiB. CPU runs use FP32.

```bash
python -m baselines train --output checkpoints/full-run
python -m baselines evaluate --output checkpoints/full-run
```

For a four-GPU run, use the [launcher](../scripts/train_baselines.sh) with four distinct device IDs. This command covers the same 80 fits as the single-process training command. It leaves evaluation as a separate step. Set `DATA_ROOT` and `OUTPUT` to override the default directories.

```bash
OUTPUT=checkpoints/four-gpu bash scripts/train_baselines.sh 0 1 2 3
python -m baselines evaluate --output checkpoints/four-gpu
```

### Input files and partitions

[The protocol](../baseline_protocol/protocol.json) records the split sizes, row checksums, class maps and fixed training means and standard deviations. The loader checks the ordered label digest for each split and, for all tasks except Widar3, the input digest before normalization and pooling. For NTU, this digest covers the selected channels after the dataset's fixed affine transform. For RFNet and AI-RAN, it covers time-major float32 values.

- **[NTU-Fi HAR](../dataloaders/NTU_Datasets/HAR/README.md) and [HumanID](../dataloaders/NTU_Datasets/HumanID/README.md)** use separate train and test folders. The zero-based row numbers refer to files within each folder. Both use the class order defined by the training folders.
- **[RFNet](../dataloaders/RFNet/README.md), [WiCount](../dataloaders/AI_RAN_Datasets/WiCount/README.md) and [WiGesture](../dataloaders/AI_RAN_Datasets/WiGesture/README.md)** use a NumPy permutation with seed 42, taking test rows first. The two WiGesture tasks use the same rows.
- **[WiFall](../dataloaders/AI_RAN_Datasets/WiFall/README.md)** uses the same [grouped split](../baseline_protocol/wifall.npz) for both tasks. Windows connected by identical frames stay together. All three AI-RAN datasets require prepared magnitude and label arrays in reference order. The [AI-RAN guide](../dataloaders/AI_RAN_Datasets/README.md) describes the window format and row checks.
- **[XRF55](../dataloaders/XRF55_repo/README.md)** uses a PyTorch permutation with seed 42 after packing. Each row of the [packing index](../baseline_protocol/xrf55.npz) gives the scene, user, action and repetition. To rebuild the arrays from the prepared WiFi files under `Scene1/Scene1/WiFi/` through `Scene4/Scene4/WiFi/`, run the command below.
- **[Widar3](../dataloaders/Widar3/README.md)** uses the [fixed row lists](../dataloaders/Widar3/split.npz) in `wifi_data/widar3-v1.h5`. Train and test use disjoint gesture events. The reference training run read cached, standardized windows of shape 100 × 90. The script computes them directly from the HDF5 output of the public builder.

```bash
python -m baselines pack-xrf55 --source wifi_data/xrf55_all/xrf55
```

### Training procedure

The [training record](../baseline_protocol/training.csv) lists sample counts, epochs, optimizer steps and checkpoint hashes for all 80 runs. Elapsed times cover initialization, optimization and logging on a shared machine.

| Setting | Reference run |
| --- | --- |
| Initialization | Random, seed 42 for every task and method |
| Shuffle | Seed 42 plus the one-based epoch number |
| Budget | 40 epochs, batch size 256, keep the last partial batch |
| Optimization | Fused Adam, cosine learning rate from 0.0004 to 0.00002 |
| Loss | Cross-entropy, label smoothing 0.03 |
| Precision | BF16 autocast during training, FP32 for evaluation |
| Checkpoint selection | Final epoch for every run |

The baselines use the feature views in [willm.py](../willm.py), with amplitude alone for WiFall action recognition. Widar3 shifts each training sequence by up to three pooled time steps, repeating edge values at the boundary. ResNet50 and ResNet101 use classifier dropout of 0.2 and mask one contiguous 8% time span per training window on all tasks except NTUHAR, Xrf55 and Widar3. Augmentation runs during training only.

The MLP has a 1,024-unit first hidden layer. The recurrent networks use 256 hidden units per direction. The RNN has two layers and the other recurrent models have one. The bidirectional LSTM concatenates the final states from both directions. The Transformer uses a single encoder layer with 8 heads, width 256 and a 1,024-unit feed-forward layer. It classifies the last position. The ResNets use signal views as image channels and preserve the subcarrier and time axes.

## Run the offline tests

These tests cover the split indices, input shapes, signal processing and model serialization. They use synthetic inputs and temporary checkpoints.

```bash
python -m unittest discover -s dataloaders/Widar3
python -m unittest discover -s tests
```
