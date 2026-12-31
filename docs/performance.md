# Widar3 · Repeated evaluation

[Homepage](../README.md) · [Data preparation](../dataloaders/Widar3/README.md)

One NVIDIA RTX 6000D ran the WiLLM 1.0 joint checkpoint in FP32 with batches of 256. The timed region starts with a prepared dataset and a loaded model. It includes input loading, device transfer, classification and computation of the metrics and prediction digest. CUDA was synchronized before and after timing.

## How the cache works

The existing block cache holds float32 matrices of shape `[90, 1000]`. For each partition the model applies the training scale, transposes to time-major order and averages consecutive groups of ten time steps. The optional cache saves these deterministic inputs as `[100, 90]`. Training augmentation runs after loading. A different row order, source version, scaling or pooling stride selects a different cache file. Labels come from the active dataset.

The cached representation needs 36,000 bytes per example. Together the two splits use 9,521,676,000 bytes for the feature values (8.87 GiB). This layout supports the stride-10 checkpoint. Experiments that require finer time resolution need the original inputs.

## Measurements in seconds

| Operation | Block cache | Pooled cache |
| --- | --- | --- |
| Training inputs to GPU | 17.5715, 13.1558 | 1.6617, 1.6633 |
| Test set evaluation | 10.4470, 3.5295, 3.3935, 3.4646, 3.4239, 3.5084 | 1.1859, 1.1577, 1.1508, 1.1510, 1.1498, 1.1556 |

The first evaluation with the block cache took 10.4470 seconds. All six runs per path are included in the medians of 3.4865 and 1.1533 seconds. The paths ran in blocks of four passes in the order original, pooled, pooled, original. The model ran four warm-up batches before timing.

Building the training cache while staging the inputs took 38.4793 seconds. Building the test cache while evaluating took 12.0333 seconds. Both measurements include writing to local storage. These one-time costs depend on disk throughput and available memory. Staging occurs before the training loop, so its speedup applies once per load.

## Checks

- The training set contained 211,585 examples. The two paths produced exactly equal float32 inputs and integer labels.
- The test set contained 52,906 examples. Every timed run matched the saved joint checkpoint predictions in row order.
- A separate readback of the sharded inputs produced zero changed predictions for both the pretrained checkpoint and the Widar3 fine-tuned checkpoint against their respective references.
- The homepage loader and training-step results come from separate development benchmarks. Their speedups measure different operations.
