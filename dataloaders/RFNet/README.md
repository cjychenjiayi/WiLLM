# RF-Net

[Dataset index](../../DATASETS.md) · [WiLLM 1.0](../../README.md) · [BibTeX](../../docs/datasets.bib)

## Download

Open the [RF-Net data folder](https://drive.google.com/drive/folders/1Ns2rEi0VAX2h-At4cb7Ll-3bjXKhjgPM?usp=sharing) linked by the [authors](https://github.com/di0002ya/RFNet#data-downloading). Select the **100-scenario** feature and label tensors together.

## Check the data

| Path | Expected tensor |
| --- | --- |
| `wifi_data/RF-Net/X_100_scenarios.pth` | `[100, 6, 20, 512, 60]` |
| `wifi_data/RF-Net/Y_100_scenarios.pth` | `[100, 6, 20, 6]` |

The first three axes index scenario, class and example. Flatten those axes in the same order for both files. Each CSI example has 512 time steps and 60 features. Each label is a six-way one-hot vector.

WiLLM uses `RFNet` with 9,600 training and 2,400 test examples. The sample split can include the same scenario in both sets. The model averages four adjacent time steps per token.

## What to cite

Shuya Ding, Zhe Chen, Tianyue Zheng and Jun Luo, [RF-Net: A Unified Meta-Learning Framework for RF-Enabled One-Shot Human Activity Recognition](https://doi.org/10.1145/3384419.3430735) (ACM SenSys, 2020).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@inproceedings{ding2020rfnet,
  author     = {Ding, Shuya and Chen, Zhe and Zheng, Tianyue and Luo, Jun},
  title      = {{RF-Net: A Unified Meta-Learning Framework for RF-Enabled One-Shot Human Activity Recognition}},
  booktitle  = {Proceedings of the 18th Conference on Embedded Networked Sensor Systems},
  year       = {2020},
  pages      = {517--530},
  doi        = {10.1145/3384419.3430735}
}
```

</details>
