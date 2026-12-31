![WiLLM 1.0 — Ten WiFi sensing tasks share one transformer](docs/assets/willm.svg)

<h2 align="center">The Universal Language of CSI<br>Unifying Wireless Sensing Across Devices and Environments</h2>

<p align="center">Jiayi Chen · Weiting Ou · Guangxu Zhu</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.09727">Paper</a> ·
  <a href="#willm-10-updates">Updates</a> ·
  <a href="#using-willm">Model</a> ·
  <a href="#widar3-performance">Performance</a> ·
  <a href="#datasets-and-splits">Datasets</a> ·
  <a href="#citation">Citation</a>
</p>

WiLLM learns from WiFi channel state information (CSI) across ten sensing tasks. Each task has its own encoder and classifier. All ten share a transformer during pretraining.

> **Documentation preview** · The model code, checkpoints and split files are pending release.

## WiLLM 1.0 updates

- **6.83× higher data loading throughput on Widar3.** The loader caches blocks aligned with the source HDF5 file. Subsequent runs memory-map those blocks.
- **2.33× higher training throughput on Widar3.** The updated loop uses BF16 mixed precision and fused AdamW. [See the measurements](#widar3-performance).
- **Smaller classifiers.** Each classifier reads one 256-dimensional summary token. The 22-class Widar3 classifier has 5,654 parameters, including biases.
- **Recording-aware splits.** WiFall windows that share frames stay together. Widar3 keeps all receiver views of the same gesture event on one side of the split.

## Using WiLLM

**Choose a checkpoint.** Use the joint checkpoint to switch among all ten tasks. For a single task, use its fine-tuned checkpoint. Each fine-tuning run starts from the same joint weights and updates the shared transformer, the selected encoder and its classifier.

**Choose a task.** A single WiFall recording supports both action recognition and identification. Each window has 100 time steps and 52 subcarriers.

| Question | Task key | Input shape | Output logits |
| --- | --- | --- | --- |
| What action occurred? | `WiFallact` | `[batch, 100, 52]` | `[batch, 5]` |
| Who performed it? | `WiFallid` | `[batch, 100, 52]` | `[batch, 10]` |

**Read the prediction.** Normalize the input with the task’s training statistics. Run the model in evaluation mode and use `logits.argmax(dim=-1)` to get one class index per window. Look up each index in the task’s label map.

<details>
<summary>How the model turns a CSI window into a prediction</summary>

A task-specific temporal CNN encodes the window as a sequence of 256-dimensional vectors. WiLLM computes the mean and standard deviation over time, projects them into one token and appends it to the sequence. The last token can attend to every preceding time step.

The shared GPT-style transformer has four layers and four attention heads per layer. A linear classifier maps the final token to one score per class. For Widar3, that gives `256 × 22 + 22 = 5,654` classifier parameters.

</details>

## Widar3 performance

We timed each operation separately on one NVIDIA RTX 6000D. Pretraining combines classification and CSI reconstruction. The inference path skips reconstruction, loss computation and the attention cache.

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

## Datasets and splits

Start with [NTU-Fi HAR](dataloaders/NTU_Datasets/README.md) for a six-class activity recognition example. Keep the original `train_amp/` and `test_amp/` directories and their class folders. The table lists the sample counts used in the WiLLM 1.0 split audit. Paired tasks use the same rows.

| Data source | Task keys | Train | Test |
| --- | --- | ---: | ---: |
| [NTU-Fi HAR](dataloaders/NTU_Datasets/README.md) | `NTUHAR` | 936 | 264 |
| [NTU-Fi HumanID](dataloaders/NTU_Datasets/README.md) | `NTUHumanID` | 294 | 546 |
| [RF-Net](dataloaders/RFNet/README.md) | `RFNet` | 9,600 | 2,400 |
| [XRF55](dataloaders/XRF55_repo/README.md) | `Xrf55` | 17,600 | 4,400 |
| [WiCount](dataloaders/AI_RAN_Datasets/README.md) | `WiCount` | 624 | 156 |
| [WiFall](dataloaders/AI_RAN_Datasets/README.md) | `WiFallact`, `WiFallid` | 1,414 | 348 |
| [WiGesture](dataloaders/AI_RAN_Datasets/README.md) | `WiGestureact`, `WiGestureid` | 2,214 | 554 |
| Widar3 | `Widar3` | 211,585 | 52,906 |

**Split checks.** We fit normalization statistics on training data and reuse them at evaluation. We checked for exact duplicates before temporal pooling. Across all ten tasks, zero complete windows and zero individual frames appeared in both training and test data. A person or environment can appear in both sets.

**Data access.** The [dataset catalog](DATASETS.md) links to source and preparation notes. WiCount, WiFall and WiGesture require locally prepared arrays. The packed Widar3 file is also required locally. The original guides describe file layouts and earlier loader APIs.

## Citation

```bibtex
@article{chen2026universal,
  title   = {The Universal Language of {CSI}: Unifying Wireless Sensing Across Devices and Environments},
  author  = {Chen, Jiayi and Ou, Weiting and Zhu, Guangxu},
  journal = {arXiv preprint arXiv:2607.09727},
  year    = {2026}
}
```

WiLLM is licensed under the [MIT License](LICENSE). Each dataset remains subject to its provider’s terms. Please cite the original dataset papers when using their data.
