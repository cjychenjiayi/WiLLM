![WiLLM 1.0 — Ten WiFi sensing tasks share one transformer](docs/assets/willm.svg)

<h2 align="center">The Universal Language of CSI<br>Unifying Wireless Sensing Across Devices and Environments</h2>

<p align="center">Jiayi Chen · Weiting Ou · Guangxu Zhu</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.09727">Paper</a> ·
  <a href="#acknowledgments">Acknowledgments</a> ·
  <a href="#willm-10-updates">Updates</a> ·
  <a href="#using-willm">Model</a> ·
  <a href="#widar3-performance">Performance</a> ·
  <a href="DATASETS.md">Downloads &amp; citations</a> ·
  <a href="#citation">Citation</a>
</p>

WiLLM learns from WiFi channel state information (CSI) across ten sensing tasks. Each task has its own encoder and classifier. All ten share a transformer during pretraining.

**Start here** · [Build Widar3 from raw CSI](dataloaders/Widar3/README.md#build-the-willm-hdf5) · [Inference code](willm.py) · [Evaluate Widar3](evaluate_widar.py)

## Acknowledgments

Special thanks to **[Zijian Zhao](https://zijianzhao.netlify.app/)** and **[Haolong Chen](https://ifreasonable.github.io/)**. We encourage you to explore their publications and cite the work you build on.

Five of WiLLM’s ten tasks use datasets introduced in papers by **Zijian Zhao**, **[Guangxu Zhu](https://sites.google.com/view/guangxuzhu/)** and their coauthors. If you use these datasets, please cite the corresponding papers.

| Dataset | Original paper | Citation |
| --- | --- | --- |
| **[WiCount](dataloaders/AI_RAN_Datasets/WiCount/README.md)** | **[CSI-BERT2](https://doi.org/10.1109/tmc.2025.3640420)** · IEEE TMC, 2026 | [BibTeX](dataloaders/AI_RAN_Datasets/WiCount/README.md#what-to-cite) |
| **[WiFall](dataloaders/AI_RAN_Datasets/WiFall/README.md)** | **[KNN-MMD](https://doi.org/10.1109/tmc.2025.3644902)** · IEEE TMC, 2026 | [BibTeX](dataloaders/AI_RAN_Datasets/WiFall/README.md#what-to-cite) |
| **[WiGesture](dataloaders/AI_RAN_Datasets/WiGesture/README.md)** | **[CSI-BERT](https://doi.org/10.1109/INFOCOMWKSHPS61880.2024.10620769)** · IEEE INFOCOM Workshops, 2024 | [BibTeX](dataloaders/AI_RAN_Datasets/WiGesture/README.md#what-to-cite) |

For a broader perspective, see the [survey of domain-specific foundation models](https://doi.org/10.1007/s11432-025-4498-2) by **Haolong Chen** and coauthors, including **Zijian Zhao** and **Guangxu Zhu**. [BibTeX for these papers](docs/datasets.bib)

## WiLLM 1.0 updates

**Version 1.0 focuses on training and inference infrastructure.** We measured how long it takes to load CSI, update the model and evaluate a saved checkpoint. The largest dataset, Widar3, serves as the timing benchmark.

- **6.83× higher data loading throughput on Widar3.** The loader caches blocks aligned with the source HDF5 file. Subsequent runs memory-map those blocks.
- **2.33× higher training throughput on Widar3.** The updated loop uses BF16 mixed precision and fused AdamW. [See the measurements](#widar3-performance).
- **3.02× higher throughput for repeated Widar3 evaluation.** A second cache stores the model inputs after temporal pooling. All 52,906 predictions matched the reference run.
- **Smaller classifiers.** Each classifier reads one 256-dimensional summary token. The 22-class Widar3 classifier has 5,654 parameters, including biases.
- **Recording-aware splits.** WiFall windows that share frames stay together. Widar3 keeps all receiver views of the same gesture event on one side of the split.

## Using WiLLM

This release includes the Widar3 preprocessing code and split indices, the ten-task inference model and the Widar3 evaluator. Model weights and datasets are separate from this Git repository. Training scripts are outside this release.

**Choose a checkpoint.** Use the joint checkpoint to switch among all ten tasks. For a single task, use its fine-tuned checkpoint. Each fine-tuning run starts from the same joint weights and updates the shared transformer, the selected encoder and its classifier.

Install the dependencies from the repository root. The inference code was tested with Python 3.12, PyTorch 2.10 and Transformers 5.1.0. CPU inference works offline with a local checkpoint directory.

```bash
python -m pip install -r requirements.txt
```

The examples use `./WiLLM-1.0` as the local model directory. Place the joint `config.json` and `model.safetensors` at its root. Task-specific checkpoints use the same two filenames inside a task folder, e.g. `WiLLM-1.0/Widar3/`. The loader also accepts a Hugging Face model ID. It reads configuration and Safetensors weights only.

### Example · NTU-Fi activity recognition

Start with the [NTU-Fi HAR download and file check](dataloaders/NTU_Datasets/HAR/README.md). The first test file in sorted order is `test_amp/box/box16.mat`. The joint checkpoint predicted **box** for this recording before task-specific fine-tuning.

```bash
python willm.py --model ./WiLLM-1.0 --task NTUHAR \
  --input wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat
```

```json
{"task": "NTUHAR", "variant": "joint", "class_id": 0, "label": "box"}
```

Add `--finetuned` to use the NTUHAR checkpoint or `--device cuda` for GPU inference.

| Step | Value |
| --- | --- |
| Task key | `NTUHAR` |
| Read the MATLAB field | `CSIamp` with shape `[342, 2000]` |
| Select the first 114 channels and every eighth time step | `CSIamp[:114, ::8].T` with shape `[250, 114]` |
| Normalize, add a batch dimension and classify | `[1, 250, 114]` → six logits |
| Decode the largest logit | Class `0` → `box` |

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

## Widar3 performance

These measurements cover the experimental training and evaluation pipeline on one NVIDIA RTX 6000D. The standalone evaluator reads a new HDF5 file directly when building its cache. Pretraining combines classification and CSI reconstruction. The inference path skips reconstruction, loss computation and the attention cache.

| Measurement | Original | Updated | Change |
| --- | ---: | ---: | ---: |
| Load 1,024 examples | 306.31 ms | 44.87 ms | 6.83× faster |
| Training step | 309.95 ms | 132.75 ms | 2.33× faster |
| Peak GPU memory allocated during training | 18.86 GiB | 11.67 GiB | 38.1% less |
| Classify one batch | 33.42 ms | 30.67 ms | 8.2% less time |

<details>
<summary>Timing protocol and equivalence checks</summary>

These are separate development benchmarks on Widar3. They measure individual operations with warm data. Building the cache and running a full ten-task experiment are outside the timed region.

- **Loading** used eight batches of 128 from one block, pinned memory and zero workers on both paths. The table reports the median of five passes. All 1,024 input tensors and class IDs matched exactly.
- **Training** replayed identical batches of 256. Each run used three warm-up steps and 40 timed steps. The table averages two runs. The original FP32 loop took 309.95 ms per step. The updated loop took 251.95 ms in FP32 and 132.75 ms with BF16 and fused AdamW.
- **Inference** used the same model and one batch of 128, with five timed repetitions. Both paths produced identical class predictions on that batch.

</details>

### Reusing pooled inputs

The 1.0 checkpoint takes 100 time steps per Widar3 example. Caching those steps avoids reloading and averaging all 1,000 steps on every run. The following timings use the same joint checkpoint and the same split.

| Operation | Existing block cache | Build pooled cache | Reuse pooled cache |
| --- | ---: | ---: | ---: |
| Stage 211,585 training examples on the GPU | 15.36 s | 38.48 s | 1.66 s |
| Evaluate 52,906 test examples | 3.49 s | 12.03 s | 1.15 s |

Repeated evaluation uses the median of six runs per path with FP32, batch size 256 and one RTX 6000D. Staging measures data preparation before training, averaged over two runs. Each cache build was timed once. The prepared training tensors and labels matched exactly. [Benchmark details](docs/performance.md)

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

**Data access.** The authors distribute [WiCount, WiFall and WiGesture](dataloaders/AI_RAN_Datasets/README.md) as CSV recordings. The [Widar3 guide](dataloaders/Widar3/README.md) includes code to rebuild CSI from raw captures and check labels. Rebuilding all 267,035 packed rows preserved the predicted class on all 52,906 test examples for both saved checkpoints.

## Citation

If you use WiLLM, please cite **[The Universal Language of CSI](https://arxiv.org/abs/2607.09727)** by Jiayi Chen, Weiting Ou and **Guangxu Zhu**. Please also credit the [original dataset papers](DATASETS.md) used in your experiments.

```bibtex
@article{chen2026universal,
  title   = {The Universal Language of {CSI}: Unifying Wireless Sensing Across Devices and Environments},
  author  = {Chen, Jiayi and Ou, Weiting and Zhu, Guangxu},
  journal = {arXiv preprint arXiv:2607.09727},
  year    = {2026}
}
```

WiLLM is licensed under the [MIT License](LICENSE). Each dataset remains subject to its provider’s terms. Please cite the original dataset papers when using their data.
