![WiLLM 1.0 — Ten WiFi sensing tasks share one transformer](docs/assets/willm.svg)

<h2 align="center">The Universal Language of CSI<br>Unifying Wireless Sensing Across Devices and Environments</h2>

<p align="center">Jiayi Chen · Weiting Ou · Guangxu Zhu</p>

<p align="center">
  <a href="https://doi.org/10.1109/MCOM.001.2600216">IEEE ComMag</a> ·
  <a href="https://arxiv.org/abs/2607.09727">arXiv</a> ·
  <a href="#willm-10-updates">Updates</a> ·
  <a href="#acknowledgments">Acknowledgments</a> ·
  <a href="#using-willm">Model</a> ·
  <a href="docs/baselines.md">Baselines</a> ·
  <a href="DATASETS.md">Datasets</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#infrastructure-performance">Speed</a>
</p>

WiLLM learns from WiFi channel state information (CSI) across ten sensing tasks. Each task has its own encoder and classifier. All ten share a transformer during pretraining.

## WiLLM 1.0 updates

**Version 1.0 focuses on data loading, training and inference.** For example, on Widar3 the updated pipeline delivered **6.83×** the data loading throughput, **2.33×** the training throughput and **3.02×** the repeated evaluation throughput in [separate benchmarks](#infrastructure-performance).

- **Data preparation.** [Build Widar3 from raw CSI](dataloaders/Widar3/README.md#build-the-willm-hdf5) with Python and an optional C++ filter. The builder pairs each signal with its filename label and checks that train and test events are disjoint.
- **Training.** The experimental training loop reads cached HDF5 blocks and uses BF16 mixed precision with fused AdamW.
- **Inference.** [Load the model](willm.py) with Safetensors. A linear classifier reads the final summary token. The [Widar3 evaluator](evaluate_widar.py) can reuse pooled inputs across checkpoints.
- **Baselines.** [Train and evaluate eight single-task architectures](docs/baselines.md) on the same ten task splits. The [run record](baseline_protocol/training.csv) includes optimizer steps, timings and checkpoint hashes.

## Acknowledgments

We thank our collaborators for their help with the research and manuscript, and the dataset providers for sharing their recordings.

| Dataset | Original paper | Citation |
| --- | --- | --- |
| **[WiCount](dataloaders/AI_RAN_Datasets/WiCount/README.md)** | **[CSI-BERT2](https://doi.org/10.1109/tmc.2025.3640420)** · IEEE TMC, 2026 | [BibTeX](dataloaders/AI_RAN_Datasets/WiCount/README.md#what-to-cite) |
| **[WiFall](dataloaders/AI_RAN_Datasets/WiFall/README.md)** | **[KNN-MMD](https://doi.org/10.1109/tmc.2025.3644902)** · IEEE TMC, 2026 | [BibTeX](dataloaders/AI_RAN_Datasets/WiFall/README.md#what-to-cite) |
| **[WiGesture](dataloaders/AI_RAN_Datasets/WiGesture/README.md)** | **[CSI-BERT](https://doi.org/10.1109/INFOCOMWKSHPS61880.2024.10620769)** · IEEE INFOCOM Workshops, 2024 | [BibTeX](dataloaders/AI_RAN_Datasets/WiGesture/README.md#what-to-cite) |

## Paper overview

![Figure 1 from the WiLLM paper. A shared CSI representation connects different WiFi devices and environments to multiple sensing tasks.](docs/assets/paper-overview.png)

*Conceptual diagram from Figure 1 of the [WiLLM preprint](https://arxiv.org/pdf/2607.09727#page=2). Task-specific encoders map recordings from different devices into a shared representation.*

## Using WiLLM

This release includes the Widar3 preprocessing code and split indices, the ten-task inference model and the Widar3 evaluator. The WiLLM weights used in the examples have not been released. Datasets are distributed separately. The joint pretraining loop is separate from this release.

**Choose a checkpoint.** Use the joint checkpoint to switch among all ten tasks. For a single task, use its fine-tuned checkpoint. Each fine-tuning run starts from the same joint weights and updates the shared transformer, the selected encoder and its classifier.

Install the dependencies from the repository root. The inference code was tested with Python 3.12, PyTorch 2.10 and Transformers 5.1.0. CPU inference works offline with a local checkpoint directory.

```bash
python -m pip install -r requirements.txt
```

The examples use `./WiLLM-1.0` as the local model directory. Place the joint `config.json` and `model.safetensors` at its root. Task-specific checkpoints use the same two filenames inside a task folder, e.g. `WiLLM-1.0/Widar3/`. The loader also accepts a Hugging Face model ID. It reads configuration and Safetensors weights only.

### Example · NTU-Fi activity recognition

Start with the [NTU-Fi HAR download and file check](dataloaders/NTU_Datasets/HAR/README.md). The first test file in sorted order is `test_amp/box/box16.mat`. The banner plots six channels from this recording. The figure below follows the same sample through the joint checkpoint. [Sample, checksums and plotting instructions](docs/visualizations.md) · [Plotting code](visualize.py)

![NTU-Fi HAR input, temporal CNN activations and final 256-dimensional transformer token](docs/assets/inside-willm.svg)

*Time runs left to right in the first two panels. We average adjacent cells and scale each row for display. The grid on the right shows the 256 values of the final token after the shared transformer.*

```bash
python willm.py --model ./WiLLM-1.0 --task NTUHAR \
  --input wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat
```

Add `--finetuned` to use the NTUHAR checkpoint or `--device cuda` for GPU inference.

| Step | Value |
| --- | --- |
| Task key | `NTUHAR` |
| Read the MATLAB field | `CSIamp` with shape `[342, 2000]` |
| Select the first 114 channels and every eighth time step | `CSIamp[:114, ::8].T` with shape `[250, 114]` |
| Normalize, add a batch dimension and classify | `[1, 250, 114]` → six logits |

The class order is `box`, `circle`, `clean`, `fall`, `run`, `walk`. The [dataset guide](dataloaders/NTU_Datasets/HAR/README.md) includes the preprocessing constants and a runnable input check.

### Input formats

Pass one unnormalized matrix to the CLI. For Python, prepend the batch dimension and call `model(task, tensor)`. The model applies the saved scales and temporal pooling. For tasks without a stored class name, `label` is the zero-based class index as a string.

| Task key | Shape of one input | Source |
| --- | --- | --- |
| `NTUHAR`, `NTUHumanID` | 342 × 2,000 | Original `CSIamp` matrix from a MATLAB file |
| `Widar3` | 90 × 1,000 | One reconstructed amplitude array from the [Widar3 guide](dataloaders/Widar3/README.md) |
| `Xrf55` | 270 × 1,000 | Prepared WiFi amplitude |
| `RFNet` | 512 × 60 | Time-major scenario example |
| `WiCount`, `WiFallact`, `WiFallid`, `WiGestureact`, `WiGestureid` | 100 × 52 | One linear-magnitude window |

For a local check without any training data or checkpoints, run the offline tests. They exercise packet parsing, filtering, label alignment, split separation, axis order and model serialization.

```bash
python -m unittest discover -s dataloaders/Widar3
python -m unittest discover -s tests
```

<details>
<summary>How the model turns a CSI window into a prediction</summary>

A task-specific temporal CNN encodes the window as a sequence of 256-dimensional vectors. WiLLM computes the mean and standard deviation over time, projects them into one token and appends it to the sequence. The last token can attend to every preceding time step.

The shared GPT-style transformer has four layers and four attention heads per layer. A linear classifier maps the final token to one score per class. For Widar3, that gives `256 × 22 + 22 = 5,654` classifier parameters.

</details>

## Datasets and splits

**[Data downloads, preparation and citations](DATASETS.md)** · [BibTeX](docs/datasets.bib)

The table lists the sample counts used in the WiLLM 1.0 split audit. Paired tasks use the same rows.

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

**Split checks.** We fit normalization statistics on training data and reuse them at evaluation. We checked for exact duplicates before temporal pooling. Across all ten tasks, zero complete windows and zero individual frames appeared in both training and test data. A person or environment can appear in both sets.

**Data access.** The authors distribute [WiCount, WiFall and WiGesture](dataloaders/AI_RAN_Datasets/README.md) as CSV recordings. The [Widar3 guide](dataloaders/Widar3/README.md) includes code to rebuild CSI from raw captures and check labels.

## Citation

If you use WiLLM, please cite our [IEEE Communications Magazine article](https://doi.org/10.1109/MCOM.001.2600216). The [IEEE Xplore record](https://ieeexplore.ieee.org/document/11717676) lists it as Early Access, published October 1, 2026.

```bibtex
@article{chen2026universal,
  title   = {The Universal Language of {CSI}: Unifying Wireless Sensing Across Devices and Environments},
  author  = {Chen, Jiayi and Ou, Weiting and Zhu, Guangxu},
  journal = {IEEE Communications Magazine},
  year    = {2026},
  pages   = {1--8},
  doi     = {10.1109/MCOM.001.2600216}
}
```

<details>
<summary>arXiv preprint · BibTeX</summary>

```bibtex
@article{chen2026universalpreprint,
  title   = {The Universal Language of {CSI}: Unifying Wireless Sensing Across Devices and Environments},
  author  = {Chen, Jiayi and Ou, Weiting and Zhu, Guangxu},
  journal = {arXiv preprint arXiv:2607.09727},
  year    = {2026}
}
```

</details>

WiLLM is licensed under the [MIT License](LICENSE). Each dataset remains subject to its provider’s terms. Please cite the [original dataset papers](DATASETS.md) when using their data.

## Infrastructure performance

### Example · Widar3

We measured each operation separately on one NVIDIA RTX 6000D. The chart compares throughput with warm caches. [Timing data](docs/figure-data/widar3-timings.json) · [Plotting code](visualize.py) Each bar uses its own original implementation as the 1× reference.

![Widar3 throughput improvements of 6.83× for loading, 2.33× for training and 3.02× for repeated evaluation](docs/assets/throughput.svg)

| Measurement | Original | Updated | Change |
| --- | ---: | ---: | ---: |
| Load 1,024 examples | 306.31 ms | 44.87 ms | 6.83× faster |
| Training step | 309.95 ms | 132.75 ms | 2.33× faster |
| Evaluate 52,906 examples with a warm cache | 3.4865 s | 1.1533 s | 3.02× faster |
| Peak GPU memory allocated during training | 18.86 GiB | 11.67 GiB | 38.1% less |
| Classify one batch | 33.42 ms | 30.67 ms | 8.2% less time |

<details>
<summary>Timing protocol and equivalence checks</summary>

Cache construction and full ten-task training are outside the timed region. Pretraining combines classification and CSI reconstruction. Inference skips reconstruction and loss computation.

- **Loading** used eight batches of 128 from one block, pinned memory and zero workers on both paths. The table reports the median of five passes. All 1,024 input tensors and class IDs matched exactly.
- **Training** replayed identical batches of 256. Each run used three warm-up steps and 40 timed steps. The table averages two runs. The original FP32 loop took 309.95 ms per step. The updated loop took 251.95 ms in FP32 and 132.75 ms with BF16 and fused AdamW.
- **Inference** used the same model and one batch of 128, with five timed repetitions. Both paths produced identical class predictions on that batch.

</details>

#### Reusing pooled inputs

The 1.0 checkpoint takes 100 time steps per Widar3 example. Caching those steps avoids reloading and averaging all 1,000 steps on every run. The following timings use the same joint checkpoint and the same split.

| Operation | Existing block cache | Build pooled cache | Reuse pooled cache |
| --- | ---: | ---: | ---: |
| Stage 211,585 training examples on the GPU | 15.36 s | 38.48 s | 1.66 s |
| Evaluate 52,906 test examples | 3.49 s | 12.03 s | 1.15 s |

Repeated evaluation uses the median of six runs per path with FP32, batch size 256 and one RTX 6000D. Staging measures data preparation before training, averaged over two runs. Each cache build was timed once using an existing block cache. The standalone evaluator reads HDF5 directly on its first pass, so its initial runtime depends on storage throughput. The prepared training tensors and labels matched exactly. [Benchmark details](docs/performance.md)
