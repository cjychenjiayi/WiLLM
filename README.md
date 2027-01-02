![WiLLM 1.0 — Ten WiFi sensing tasks share one transformer](docs/assets/willm.svg)

<h2 align="center">The Universal Language of CSI<br>Unifying Wireless Sensing Across Devices and Environments</h2>

<p align="center">Jiayi Chen · Weiting Ou · Guangxu Zhu</p>

<p align="center">
  <a href="#infrastructure-performance">Performance</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="DATASETS.md">Datasets</a> ·
  <a href="#citation">Citation</a>
</p>

This repository accompanies our [IEEE Communications Magazine paper](https://doi.org/10.1109/MCOM.001.2600216) ([arXiv preprint](https://arxiv.org/abs/2607.09727)). WiLLM uses one shared transformer with task-specific encoders and classifiers for ten WiFi sensing tasks.

## Infrastructure performance

**WiLLM v1.0 vs. WiLLM v0.1** · On Widar3, v1.0 loads batches **6.83× faster** and runs training steps **2.33× faster** with **38.1% less peak GPU memory**. We measured each operation separately on one NVIDIA RTX 6000D with warm caches.

| Operation | WiLLM v0.1 | WiLLM v1.0 | Change |
| --- | ---: | ---: | ---: |
| Load 1,024 examples | 306.31 ms | 44.87 ms | 6.83× faster |
| Training step, batch of 256 | 309.95 ms | 132.75 ms | 2.33× faster |
| Peak GPU memory during training | 18.86 GiB | 11.67 GiB | 38.1% less |
| Predict 128 labels | 33.42 ms | 30.67 ms | 8.2% less time |

**Cache reuse in v1.0** · With the same joint checkpoint, evaluating 52,906 examples took 3.4865 s from cached blocks and 1.1533 s from cached pooled inputs (**3.02× faster**).

![Widar3 throughput gains for v1.0 versus v0.1 on loading and training, and for pooled versus block caching within v1.0](docs/assets/throughput.svg)

[Benchmark setup and cache costs](docs/performance.md) · [Timing data](docs/figure-data/widar3-timings.json) · [Plotting code](scripts/visualize.py)

## Quickstart

Run a [GRU checkpoint from Hugging Face](https://huggingface.co/cjy14741/WiLLM-1.0-Baselines) on [NTU-Fi HAR](dataloaders/NTU_Datasets/HAR/README.md). Extract the dataset to `wifi_data/NTU-Fi_HAR/`, then run these commands from the repository root.

```bash
python -m pip install -r baselines/requirements.txt
hf download cjy14741/WiLLM-1.0-Baselines NTUHAR/GRU/model.safetensors --local-dir checkpoints/baselines
python -m baselines evaluate --tasks NTUHAR --methods GRU
```

| Goal | Where to start |
| --- | --- |
| Download a baseline | [Hugging Face](https://huggingface.co/cjy14741/WiLLM-1.0-Baselines) has 50 individual checkpoints. [GitHub Releases](https://github.com/cjychenjiayi/WiLLM/releases/tag/v1.0-baselines) groups them by architecture. |
| Train a baseline | [Training guide](docs/baselines.md) for eight architectures across ten tasks · [Run records](baseline_protocol/training.csv) |
| Prepare Widar3 | [Build the HDF5 file from raw captures](dataloaders/Widar3/README.md#build-the-willm-hdf5) and verify the split |
| Explore the shared model | [WiLLM architecture and inference](#using-willm) · [Model code](willm.py) |

## Acknowledgments

We thank [**Zijian Zhao**](https://zijianzhao.netlify.app/) and [**Haolong Chen**](https://ifreasonable.github.io/) for their help with the research and preparation of this manuscript. We encourage readers to explore their publications and cite the papers they build on.

We also thank the dataset providers for sharing their recordings. If you use WiCount, WiFall or WiGesture, please cite the corresponding paper below.

| Dataset | Original paper | Citation |
| --- | --- | --- |
| **[WiCount](dataloaders/AI_RAN_Datasets/WiCount/README.md)** | **[CSI-BERT2](https://doi.org/10.1109/tmc.2025.3640420)** · IEEE TMC, 2026 | [BibTeX](dataloaders/AI_RAN_Datasets/WiCount/README.md#what-to-cite) |
| **[WiFall](dataloaders/AI_RAN_Datasets/WiFall/README.md)** | **[KNN-MMD](https://doi.org/10.1109/tmc.2025.3644902)** · IEEE TMC, 2026 | [BibTeX](dataloaders/AI_RAN_Datasets/WiFall/README.md#what-to-cite) |
| **[WiGesture](dataloaders/AI_RAN_Datasets/WiGesture/README.md)** | **[CSI-BERT](https://doi.org/10.1109/INFOCOMWKSHPS61880.2024.10620769)** · IEEE INFOCOM Workshops, 2024 | [BibTeX](dataloaders/AI_RAN_Datasets/WiGesture/README.md#what-to-cite) |

## Using WiLLM

![Figure 1 from the WiLLM paper. A shared CSI representation connects different WiFi devices and environments to multiple sensing tasks.](docs/assets/paper-overview.png)

*Figure 1 from the [paper](https://arxiv.org/pdf/2607.09727#page=2). Each encoder maps its device’s CSI to a shared representation.*

### Example · NTU-Fi activity recognition

The banner and the figure below use the same recording, `test_amp/box/box16.mat` from [NTU-Fi HAR](dataloaders/NTU_Datasets/HAR/README.md). We captured the activations in one forward pass through the joint WiLLM checkpoint.

![NTU-Fi HAR input and CNN sequence above three individual tokens from box16.mat](docs/assets/inside-willm.svg)

The top row shows all 250 time steps. **Each grid below shows one token**, with one of its 256 features per cell. The left grid is the CNN output at the last time step. The middle grid summarizes all 250 CNN tokens. The right grid is the vector passed to the classifier after the shared transformer processes the full sequence.

[Sample and token checksums](docs/visualizations.md) · [Visualization code](scripts/visualize.py)

<details>
<summary>Run WiLLM with a local checkpoint</summary>

The public checkpoints cover the [single-task baselines](docs/baselines.md). To run [willm.py](willm.py) with a local joint checkpoint, place `config.json` and `model.safetensors` in `./WiLLM-1.0/`.

```bash
python -m pip install -r requirements.txt
python willm.py --model ./WiLLM-1.0 --task NTUHAR \
  --input wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat
```

For a fine-tuned checkpoint, place the same two files in `WiLLM-1.0/NTUHAR/` and add `--finetuned`. Use `--device cuda` for GPU inference.

</details>

<details>
<summary>Model architecture and input shapes</summary>

The temporal CNN produces one 256-dimensional vector per step. WiLLM projects their temporal means and standard deviations into a summary token and appends it to the sequence. The shared transformer has four layers and four attention heads per layer. A linear classifier reads the final summary position.

| Step | Value |
| --- | --- |
| Task key | `NTUHAR` |
| Read the MATLAB field | `CSIamp` with shape `[342, 2000]` |
| Select the first 114 channels and every eighth time step | `CSIamp[:114, ::8].T` with shape `[250, 114]` |
| Normalize and add a batch dimension | `[1, 250, 114]` |
| Combine amplitude and time-standardized features, then run the temporal CNN | `[1, 228, 250]` → `[1, 256, 250]` |
| Transpose to time-major order and append one summary token | `[1, 250, 256]` → `[1, 251, 256]` |
| Classify the transformer's last position | `[1, 256]` → six logits |

The class order is `box`, `circle`, `clean`, `fall`, `run`, `walk`. The [dataset guide](dataloaders/NTU_Datasets/HAR/README.md) includes an input check and preprocessing constants.

### Input formats

Pass one unnormalized matrix to the CLI. For Python, prepend the batch dimension and call `model(task, tensor)`. The model applies the saved scales and temporal pooling. For tasks without a stored class name, `label` is the zero-based class index as a string.

| Task key | Shape of one input | Source |
| --- | --- | --- |
| `NTUHAR`, `NTUHumanID` | 342 × 2,000 | Original `CSIamp` matrix from a MATLAB file |
| `Widar3` | 90 × 1,000 | One reconstructed amplitude array from the [Widar3 guide](dataloaders/Widar3/README.md) |
| `Xrf55` | 270 × 1,000 | Prepared WiFi amplitude |
| `RFNet` | 512 × 60 | Time-major scenario example |
| `WiCount`, `WiFallact`, `WiFallid`, `WiGestureact`, `WiGestureid` | 100 × 52 | One linear-magnitude window |

</details>

## Datasets and splits

[Download and preparation guides](DATASETS.md) · [Dataset BibTeX](docs/datasets.bib) · [Split metadata](baseline_protocol/protocol.json)

| Data source | Task keys | Train | Test |
| --- | --- | ---: | ---: |
| [NTU-Fi HAR](dataloaders/NTU_Datasets/HAR/README.md) | `NTUHAR` | 936 | 264 |
| [NTU-Fi HumanID](dataloaders/NTU_Datasets/HumanID/README.md) | `NTUHumanID` | 294 | 546 |
| [RF-Net](dataloaders/RFNet/README.md) | `RFNet` | 9,600 | 2,400 |
| [XRF55](dataloaders/XRF55_repo/README.md) | `Xrf55` | 17,600 | 4,400 |
| [WiCount](dataloaders/AI_RAN_Datasets/WiCount/README.md) | `WiCount` | 624 | 156 |
| [WiFall](dataloaders/AI_RAN_Datasets/WiFall/README.md) | `WiFallact`, `WiFallid` | 1,414 | 348 |
| [WiGesture](dataloaders/AI_RAN_Datasets/WiGesture/README.md) | `WiGestureact`, `WiGestureid` | 2,214 | 554 |
| [Widar3](dataloaders/Widar3/README.md) | `Widar3` | 211,585 | 52,906 |

Paired tasks share a split. Normalization uses training statistics for both partitions. People and environments may appear in both sets. See the [partition checks](docs/baselines.md#input-files-and-partitions) for each dataset.

## Citation

If you use WiLLM in your research, please cite our paper.

```bibtex
@article{chen2026universal,
  title         = {The Universal Language of {CSI}: Unifying Wireless Sensing Across Devices and Environments},
  author        = {Chen, Jiayi and Ou, Weiting and Zhu, Guangxu},
  journal       = {IEEE Communications Magazine},
  year          = {2026},
  pages         = {1--8},
  doi           = {10.1109/MCOM.001.2600216},
  eprint        = {2607.09727},
  archivePrefix = {arXiv}
}
```

WiLLM is licensed under the [MIT License](LICENSE). Each dataset remains subject to its provider’s terms. Please cite the [original dataset papers](DATASETS.md) when using their data.
