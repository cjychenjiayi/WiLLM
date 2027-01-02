# Infrastructure benchmarks on Widar3

[Overview](../README.md#infrastructure-performance) · [Widar3 preparation](../dataloaders/Widar3/README.md) · [Timing data](figure-data/widar3-timings.json) · [Plotting code](../scripts/visualize.py)

## WiLLM v1.0 vs. WiLLM v0.1

WiLLM v0.1 denotes the original loader, FP32 training loop and prediction path in these benchmarks. We measured each operation separately on one NVIDIA RTX 6000D with warm caches.

| Operation | WiLLM v0.1 | WiLLM v1.0 | Change |
| --- | ---: | ---: | ---: |
| Load 1,024 examples | 306.31 ms | 44.87 ms | 6.83× faster |
| Training step, batch of 256 | 309.95 ms | 132.75 ms | 2.33× faster |
| Peak GPU memory during training | 18.86 GiB | 11.67 GiB | 38.1% less |
| Predict 128 labels | 33.42 ms | 30.67 ms | 8.2% less time |

- **Loading.** v0.1 converts and scales each sample individually. v1.0 reads preprocessed blocks. Both loaders used pinned memory, zero workers and eight batches of 128 from one block. The table reports the median of five passes. All 1,024 tensors and class IDs matched.
- **Training.** Both loops ran classification and CSI reconstruction on identical batches. Each of two runs used three warm-up steps and 40 timed steps. With FP32, the v1.0 loop averaged 251.95 ms per step. BF16 mixed precision and fused AdamW brought that to 132.75 ms. Memory figures show the peak GPU allocation during the timed steps.
- **Prediction.** v0.1 also ran reconstruction and computed both losses. v1.0 ran classification alone. Both paths produced identical class predictions with the same model and batch. The table reports the median of five repetitions.

## Cache reuse within WiLLM v1.0

With the same v1.0 joint checkpoint and split, reusing pooled inputs made repeated evaluation **3.02× faster**. We timed cache construction separately.

| Operation | Block cache | Build and use pooled cache | Reuse pooled cache |
| --- | ---: | ---: | ---: |
| Stage 211,585 training examples on the GPU | 15.36 s | 38.48 s | 1.66 s |
| Evaluate 52,906 test examples | 3.4865 s | 12.03 s | 1.1533 s |

Staging ends before the first training step. Each build started from an existing block cache and ran once. The [standalone evaluator](../scripts/evaluate_widar.py) builds its cache from HDF5, so the first pass depends on storage throughput.

Evaluation used FP32 and batches of 256. After loading the model and running four warm-up batches, we timed input loading, device transfer, classification, metrics and the prediction digest. CUDA synchronized before and after each pass. The medians include all six passes per cache, alternating in groups of four (block, pooled, pooled, block). The [timing data](figure-data/widar3-timings.json) lists all twelve measurements.

### What the cache stores

The block cache stores float32 matrices of shape `[90, 1000]`. The model applies the training scale, transposes to time-major order and averages groups of ten time steps. The pooled cache stores the resulting `[100, 90]` matrices, using 8.87 GiB across both partitions. Training augmentation follows loading. Changes to row order, source version, scaling or pooling stride select a different cache. Labels come from the active dataset.

Both paths produced identical training inputs and labels, and identical predictions on all 52,906 test examples.
