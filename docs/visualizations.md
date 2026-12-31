# Reproducing the WiLLM figures

[Project overview](../README.md) · [Plotting code](../visualize.py) · [Benchmark details](performance.md)

Run the commands from the repository root with the dependencies in `requirements.txt`. Use `--out` to write a separate copy for comparison.

## NTU-Fi HAR example

The [banner](assets/willm.svg) and [activation panels](assets/inside-willm.svg) come from **one recording**, the first test file in lexicographic order in the [NTU-Fi HAR dataset](../dataloaders/NTU_Datasets/HAR/README.md). Its relative path is `wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat`. The MATLAB field `CSIamp` has 342 channels and 2,000 time steps.

```bash
python visualize.py --sample wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat --out /tmp/willm-plots
```

The banner plots channels 0, 19, 38, 57, 76 and 95, using zero-based indexing. Each line uses all 250 values from `CSIamp[channel, ::8]` in order. For display, each trace is centered on its own mean and divided by its largest absolute deviation. Height is relative within each channel.

The activation panels additionally require the local joint checkpoint. Its weights have not been released. The script checks the files against the digests below before running [WiLLM](../willm.py) in evaluation mode on CPU. It reads activations from the NTUHAR encoder and shared transformer during the same forward pass.

```bash
python visualize.py --model ./WiLLM-1.0 --out /tmp/willm-plots
```

| Input | SHA-256 |
| --- | --- |
| `box16.mat` | `6bb11e4113427e05ce281d9e5691695f2ab32f5b7f95cda6fa7e68cb47f5646f` |
| Joint `config.json` | `6fa81ba4ed6d6fdffa7e16efb37bdcb27850799b2676f020ae32796dc5c20655` |
| Joint `model.safetensors` | `c72a12a4ee636c0188c59f22280c6074dcbbc905fa54068b1572a6c1fd2c5dfb` |

- **CSI amplitude** uses the model input after channel selection, subsampling and normalization. Each cell averages two adjacent time steps and three adjacent channels.
- **Temporal CNN** uses the encoder output. Each cell averages two adjacent time steps and four adjacent features.
- **Final token** uses the last hidden state at the appended summary position. The 256 features are laid out in row-major order on a 16 × 16 grid. Grid position represents feature index.

The first two panels standardize each displayed row over time. Each panel clips colors at the 98.2nd percentile of its own absolute values, with 41 levels from violet through navy to mint. Compare patterns within a panel. Colors have different scales across panels.

## Infrastructure example

The [throughput chart](assets/throughput.svg) uses [measured times](figure-data/widar3-timings.json) on one NVIDIA RTX 6000D. This command redraws the chart from the recorded measurements without data or weights.

```bash
python visualize.py --timings-only --out /tmp/willm-plots
```

Each pair lists the original path first and the updated path second. The script divides the original duration by the updated duration before rounding the displayed ratio.

| JSON field | Measurement |
| --- | --- |
| `loader_median_ms` | Recorded median per path across five passes over 1,024 examples in eight pinned batches. Only the medians were retained. |
| `training_step_ms` | Two runs per path with three warm-up steps followed by 40 timed steps at batch size 256. The chart averages the two step times for each path. |
| `evaluation_s` | Six passes per path over 52,906 test examples. The chart uses the median of all six passes with each cache already built. |

These three experiments time different operations. Only repeated evaluation uses the pooled cache and the WiLLM 1.0 checkpoint. See the [cache build costs](performance.md).

## Paper overview

The [overview](assets/paper-overview.png) is a conceptual illustration extracted from Figure 1 on page 2 of the [preprint](https://arxiv.org/pdf/2607.09727). To extract the embedded image with Poppler, use the PDF with SHA-256 `08a54f90db39c8186ec09b85b63ece8c3eef35b38d9ace6ae25b7d07fe2c81a3`.

```bash
tmp=$(mktemp -d)
pdfimages -f 2 -l 2 -png WiLLM.pdf "$tmp/paper"
cmp "$tmp/paper-000.png" docs/assets/paper-overview.png
```
