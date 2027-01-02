# Reproducing the WiLLM figures

[Project overview](../README.md) · [Plotting code](../scripts/visualize.py) · [Benchmark details](performance.md)

Run the commands from the repository root with the dependencies in `requirements.txt`. Use `--out` to write a separate copy for comparison.

## NTU-Fi HAR example

The [banner](assets/willm.svg) and [activation panels](assets/inside-willm.svg) come from **one recording**, the first test file in lexicographic order in the [NTU-Fi HAR dataset](../dataloaders/NTU_Datasets/HAR/README.md). Its relative path is `wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat`. The MATLAB field `CSIamp` has 342 channels and 2,000 time steps.

```bash
python -m scripts.visualize --sample wifi_data/NTU-Fi_HAR/test_amp/box/box16.mat --out /tmp/willm-plots
```

The banner plots channels 0, 19, 38, 57, 76 and 95, using zero-based indexing. Each line uses all 250 values from `CSIamp[channel, ::8]` in order. For display, each trace is centered on its own mean and divided by its largest absolute deviation. Height is relative within each channel.

To draw the activation panels, the script loads the local joint checkpoint listed below and runs [WiLLM](../willm.py) on CPU in evaluation mode. It reads activations from the NTUHAR encoder and shared transformer during the same forward pass.

```bash
python -m scripts.visualize --model ./WiLLM-1.0 --out /tmp/willm-plots
```

| Input | SHA-256 |
| --- | --- |
| `box16.mat` | `6bb11e4113427e05ce281d9e5691695f2ab32f5b7f95cda6fa7e68cb47f5646f` |
| Joint `config.json` | `6fa81ba4ed6d6fdffa7e16efb37bdcb27850799b2676f020ae32796dc5c20655` |
| Joint `model.safetensors` | `c72a12a4ee636c0188c59f22280c6074dcbbc905fa54068b1572a6c1fd2c5dfb` |

The top row retains all 250 time steps. For display, the amplitude map averages groups of three neighboring channels and the CNN map averages groups of four neighboring features. Each displayed row is standardized over time.

### Three individual tokens

Each lower grid displays one 256-dimensional vector in row-major order, one feature per cell.

1. **CNN token 250** comes directly from the final time step of the NTUHAR encoder, after its second batch normalization. For this sample the encoder returns `[1, 256, 250]`. The plotted vector is `encoder_output[0, :, 249]`.
2. **Summary token** comes from the learned projection and layer normalization of 256 temporal means and 256 standard deviations over the entire CNN sequence. The model appends this vector at position 251.
3. **Classifier input** comes from the input to the linear classification head. It equals the transformer's output at position 251.

The plotting script checks that the CNN receives the features derived from the recording, that all 250 CNN vectors and the appended summary match the transformer's input, and that the classifier receives exactly its last hidden state. The following SHA-256 digests cover the 256 little-endian float32 values of each vector before color mapping. The reference run used one CPU thread. Different numerical libraries may change the last bits.

| Vector | SHA-256 |
| --- | --- |
| CNN token 250 | `54eec3c3b4c38569c0e79e60e44230636f260971efd78a53013fc5c4fcf11665` |
| Summary token | `91ccdb6c892d467eacf230699af8e68ebfe00160355a35535f9e2bacac8889d0` |
| Classifier input | `96ec23a5fae6e24520538c064850348a831c63b9711919cf4edcf6ec1a69d4a1` |

Each panel uses 41 colors from violet through navy to mint, clipped at the 98.2nd percentile of that panel’s absolute values.

## Infrastructure example

The [throughput chart](assets/throughput.svg) uses [measured times](figure-data/widar3-timings.json) on one NVIDIA RTX 6000D. This command redraws the chart from the recorded measurements without data or weights.

```bash
python -m scripts.visualize --timings-only --out /tmp/willm-plots
```

Loading and training compare WiLLM v0.1 with v1.0. Repeated evaluation compares the block and pooled caches within v1.0. Each bar shows the first duration divided by the second.

| JSON field | Measurement |
| --- | --- |
| `loader_median_ms` | Recorded median per path across five passes over 1,024 examples in eight pinned batches. |
| `training_step_ms` | Two runs per path with three warm-up steps followed by 40 timed steps at batch size 256. The chart averages the two step times for each path. |
| `training_peak_gib` | Peak allocated GPU memory during the same training runs. |
| `inference_median_ms` | Median time for one batch of 128 over five repetitions. |
| `evaluation_s` | Six passes per path over 52,906 test examples. The chart uses the median of all six passes with each cache already built. |

The repeated evaluation benchmark uses the pooled cache and the WiLLM 1.0 checkpoint. See [cache build costs](performance.md).

## Paper overview

The [overview](assets/paper-overview.png) is a conceptual illustration extracted from Figure 1 on page 2 of the [preprint](https://arxiv.org/pdf/2607.09727). To extract the embedded image with Poppler, use the PDF with SHA-256 `08a54f90db39c8186ec09b85b63ece8c3eef35b38d9ace6ae25b7d07fe2c81a3`.

```bash
tmp=$(mktemp -d)
pdfimages -f 2 -l 2 -png WiLLM.pdf "$tmp/paper"
cmp "$tmp/paper-000.png" docs/assets/paper-overview.png
```
