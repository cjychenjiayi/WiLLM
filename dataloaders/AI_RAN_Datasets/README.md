# AI-RAN collections

[Dataset index](../../DATASETS.md) · [All references](../../docs/datasets.bib)

## Original papers

Each dataset guide includes the paper and BibTeX entry.

| Download and citation | WiLLM tasks | Original paper | Train | Test |
| --- | --- | --- | ---: | ---: |
| **[WiCount](WiCount/README.md)** | People counting | **[CSI-BERT2](https://doi.org/10.1109/tmc.2025.3640420)** · IEEE TMC, 2026 | 624 | 156 |
| **[WiFall](WiFall/README.md)** | Action recognition and identification | **[KNN-MMD](https://doi.org/10.1109/tmc.2025.3644902)** · IEEE TMC, 2026 | 1,414 | 348 |
| **[WiGesture](WiGesture/README.md)** | Gesture recognition and identification | **[CSI-BERT](https://doi.org/10.1109/INFOCOMWKSHPS61880.2024.10620769)** · IEEE INFOCOM Workshops, 2024 | 2,214 | 554 |

Each guide links to a versioned archive from the authors and includes a checksum and file layout.

The source archives contain CSV recordings. The counts above refer to the prepared WiLLM windows. For paired tasks, keep the same row indices for both targets. Fit normalization on training rows only.
