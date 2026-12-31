# Reproducing the single-task baselines

[Home](../README.md) · [Datasets](../DATASETS.md) · [Training script](../train_baselines.py) · [Architectures](../baselines.py) · [Input checks](../baseline_data.py)

Each run trains a fresh classifier on a single task. No WiLLM checkpoint is required. The eight architectures are MLP, RNN, GRU, LSTM, BiLSTM, Transformer, ResNet50 and ResNet101. The ten tasks use the same partitions as the WiLLM 1.0 experiments.

The [training record](../baseline_protocol/training.csv) lists 80 runs from random initialization. Each row records the number of training examples, completed epochs, optimizer steps, elapsed training time and SHA-256 of the final Safetensors file. Times include model initialization, optimization and logging. Staging, checkpoint writes and evaluation are outside this interval. The elapsed times come from concurrent runs and depend on the hardware and workload. The individual checkpoint hashes identify these runs. Retraining can produce different weights.

## Train one model

Install the [baseline dependencies](../requirements-baselines.txt). The reference run used Python 3.12, PyTorch 2.10.0 and torchvision 0.25.0. Use matching builds of PyTorch and torchvision for your system.

```bash
python -m pip install -r requirements-baselines.txt
```

Download [NTU-Fi HAR](../dataloaders/NTU_Datasets/HAR/README.md) and keep its supplied directory layout. From the repository root, run the commands below in order. Training only opens the training folder. Evaluation opens the test folder and reloads the final checkpoint.

```bash
python train_baselines.py train --tasks NTUHAR --methods GRU
python train_baselines.py evaluate --tasks NTUHAR --methods GRU
```

The output directory is `checkpoints/baselines/NTUHAR/GRU/`. The script writes `epochs.jsonl` after every epoch. It saves `model.safetensors` after the final epoch and checks that reloading preserves outputs on a training batch. Use a new `--output` directory to repeat a completed run.

To use a local baseline on a single raw example, run the following from the repository root after training or extracting the checkpoint.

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

After preparing all eight data sources, omit the task and method filters for the full set. You can also assign disjoint lists of tasks or methods to separate GPUs with `CUDA_VISIBLE_DEVICES`. Each classifier trains on one GPU. The reference hardware was the NVIDIA RTX 6000D. The loader stages a whole partition on the selected device. The Widar3 training inputs alone require about 7.1 GiB. CPU runs use FP32 and can give different results.

```bash
python train_baselines.py train
python train_baselines.py evaluate
```

For a four-GPU run, use the [launcher](../scripts/train_baselines.sh) with four distinct device IDs. This command covers the same 80 fits as the single-process training command. It leaves evaluation as a separate step. Set `DATA_ROOT` and `OUTPUT` to override the default directories.

```bash
bash scripts/train_baselines.sh 0 1 2 3
python train_baselines.py evaluate
```

### Input files and partitions

[The protocol](../baseline_protocol/protocol.json) records the split sizes, row checksums, class maps and fixed training means and standard deviations. The loader checks the ordered label digest for each split and, for all tasks except Widar3, the input digest before normalization and pooling. For NTU, this digest covers the selected channels after the dataset's fixed affine transform. For RFNet and AI-RAN, it covers time-major float32 values.

- **[NTU-Fi HAR](../dataloaders/NTU_Datasets/HAR/README.md) and [HumanID](../dataloaders/NTU_Datasets/HumanID/README.md)** use separate train and test folders. The zero-based row numbers refer to files within each folder. Both use the class order defined by the training folders.
- **[RFNet](../dataloaders/RFNet/README.md), [WiCount](../dataloaders/AI_RAN_Datasets/WiCount/README.md) and [WiGesture](../dataloaders/AI_RAN_Datasets/WiGesture/README.md)** use a NumPy permutation with seed 42, taking test rows first. The two WiGesture tasks use the same rows.
- **[WiFall](../dataloaders/AI_RAN_Datasets/WiFall/README.md)** uses the same [grouped split](../baseline_protocol/wifall.npz) for both tasks. Windows connected by identical frames stay together. All three AI-RAN datasets require prepared magnitude and label arrays in reference order. The source archives contain CSV files. Their checksums alone do not verify window construction.
- **[XRF55](../dataloaders/XRF55_repo/README.md)** uses a PyTorch permutation with seed 42 after packing. Each row of the [packing index](../baseline_protocol/xrf55.npz) gives the scene, user, action and repetition. To rebuild the arrays from the prepared WiFi files under `Scene1/Scene1/WiFi/` through `Scene4/Scene4/WiFi/`, run the command below.
- **[Widar3](../dataloaders/Widar3/README.md)** uses the [fixed row lists](../dataloaders/Widar3/split.npz) in `wifi_data/widar3-v1.h5`. Train and test use disjoint gesture events. The reference training run read cached, standardized windows of shape 100 × 90. The script computes them directly from the HDF5 output of the public builder. The [reconstruction audit](../dataloaders/Widar3/README.md) documents small float32 differences in 22 pooled training values and seven pooled test values. Small numerical differences can accumulate during retraining.

```bash
python train_baselines.py pack-xrf55 --source wifi_data/xrf55_all/xrf55
```

### Training procedure

| Setting | Reference run |
| --- | --- |
| Initialization | Random, seed 42 for every task and method |
| Shuffle | Seed 42 plus the one-based epoch number |
| Budget | 40 epochs, batch size 256, keep the last partial batch |
| Optimization | Fused Adam, cosine learning rate from 0.0004 to 0.00002 |
| Loss | Cross-entropy, label smoothing 0.03 |
| Precision | BF16 autocast during training, FP32 for evaluation |
| Checkpoint selection | Final epoch for every run |

The baselines use the feature views defined in [willm.py](../willm.py) with one exception. WiFall action recognition uses amplitude alone. Widar3 shifts each training sequence by up to three pooled time steps, repeating edge values at the boundary. ResNet50 and ResNet101 use classifier dropout of 0.2 and mask one contiguous 8% time span per training window on all tasks except NTUHAR, Xrf55 and Widar3. The models use no augmentation at evaluation.

The MLP has a 1,024-unit first hidden layer. The recurrent networks use 256 hidden units per direction. The RNN has two layers and the other recurrent models have one. The bidirectional LSTM concatenates the final states from both directions. The Transformer uses a single encoder layer with 8 heads, width 256 and a 1,024-unit feed-forward layer. It classifies the last position. The ResNets use signal views as image channels and preserve the subcarrier and time axes.
