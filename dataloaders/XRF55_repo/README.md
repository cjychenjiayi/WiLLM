# XRF55 · WiFi

[Dataset index](../../DATASETS.md) · [WiLLM 1.0](../../README.md) · [BibTeX](../../docs/datasets.bib)

## Download

Open the [authors’ download table](https://aiotgroup.github.io/XRF55/). Select **mmWave, WiFi, and RFID** and keep its prepared WiFi arrays. The authors link to the [Sensing Dataset Platform](https://www.sdp8.org/Dataset?id=705e08e7-637e-49a1-aff1-b2f9644467ae) and to Kaggle [part 1](https://www.kaggle.com/datasets/xrfdataset/xrf55) and [part 2](https://www.kaggle.com/datasets/whisperyi/xrf55-2). Both parts are needed for the complete Kaggle copy. The separate raw WiFi/RFID archive requires additional decoding.

## Check the data

Look for files such as `<scene>/WiFi/01_55_05.npy`. The second component is the action number from 1 to 55. Subtract one to obtain the class index. A prepared WiFi sample has shape `[270, 1000]` in channel × time order.

| WiLLM file under `wifi_data/xrf55_all/` | Contents |
| --- | --- |
| `xrf55_data.mmap` | 22,000 rows of float32 CSI, 23,760,000,000 bytes |
| `xrf55_labels.npy` | 22,000 matching labels in 0–54 |

To build both files, place the WiFi samples under `wifi_data/xrf55_all/xrf55/Scene1/Scene1/WiFi/` through `Scene4/Scene4/WiFi/`. The packer uses the [saved file order](../../baseline_protocol/xrf55.npz) and reads the action ID from each filename.

```bash
python -m baselines pack-xrf55 --source wifi_data/xrf55_all/xrf55
```

WiLLM uses `Xrf55` with 17,600 training and 4,400 test rows sampled across the packed collection. This split can include a scene on both sides. Temporal pooling reduces 1,000 steps to 200.

## What to cite

Fei Wang, Yizhe Lv, Mengdie Zhu, Han Ding and Jinsong Han, [XRF55: A Radio Frequency Dataset for Human Indoor Action Analysis](https://doi.org/10.1145/3643543) (Proc. ACM IMWUT, 2024).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{wang2024xrf55,
  author     = {Wang, Fei and Lv, Yizhe and Zhu, Mengdie and Ding, Han and Han, Jinsong},
  title      = {{XRF55: A Radio Frequency Dataset for Human Indoor Action Analysis}},
  journal    = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  year       = {2024},
  volume     = {8},
  number     = {1},
  pages      = {1--34},
  doi        = {10.1145/3643543}
}
```

</details>
