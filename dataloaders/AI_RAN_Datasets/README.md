# AI-RAN collections

[Dataset index](../../DATASETS.md) · [All references](../../docs/datasets.bib)

## Original papers

| Download and citation | WiLLM tasks | Original paper | Train | Test |
| --- | --- | --- | ---: | ---: |
| **[WiCount](WiCount/README.md)** | People counting | **[CSI-BERT2](https://doi.org/10.1109/tmc.2025.3640420)** · IEEE TMC, 2026 | 624 | 156 |
| **[WiFall](WiFall/README.md)** | Action recognition and identification | **[KNN-MMD](https://doi.org/10.1109/tmc.2025.3644902)** · IEEE TMC, 2026 | 1,414 | 348 |
| **[WiGesture](WiGesture/README.md)** | Gesture recognition and identification | **[CSI-BERT](https://doi.org/10.1109/INFOCOMWKSHPS61880.2024.10620769)** · IEEE INFOCOM Workshops, 2024 | 2,214 | 554 |

## Preparing the windows

Each guide links to a versioned ZIP of CSV recordings and the authors’ conversion examples. The counts above refer to the prepared magnitude windows. Store each window as 100 time steps by 52 subcarriers, with a zero-based label at the same row index. Use the same windows for action and identity tasks.

The ZIP checksum verifies the original recordings. The [baseline loader](../../baselines/data.py) also checks the ordered window and label hashes against the [training protocol](../../baseline_protocol/protocol.json). If they differ, check missing-packet handling, window boundaries, row order and label mapping. Fit normalization on training rows only.
