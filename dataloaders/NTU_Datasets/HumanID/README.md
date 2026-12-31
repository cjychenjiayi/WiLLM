# NTU-Fi HumanID

[Dataset index](../../../DATASETS.md) · [WiLLM 1.0](../../../README.md) · [BibTeX](../../../docs/datasets.bib)

## Download

Open the [SenseFi data folder](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt?usp=sharing) and select **NTU-Fi-HumanID**. Extract it under `wifi_data/` on Linux, preserving folder names. The [SenseFi instructions](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark#download-processed-data) show the expected archive layout.

## Check the data

```text
wifi_data/NTU-Fi-HumanID/
├── train_amp/<class>/*.mat
└── test_amp/<class>/*.mat
```

WiLLM uses **NTUHumanID** with 294 training and 546 test files. The 14 class folders are `001` through `013` and `015`. Map the sorted folder names to consecutive indices. Keep the supplied split and use the training directory's class map for both partitions.

The following check needs SciPy. It reads one training example and counts the two sets without changing any files.

```python
from pathlib import Path
from scipy.io import loadmat

root = Path("wifi_data/NTU-Fi-HumanID")
train = sorted((root / "train_amp").glob("*/*.mat"))
test = sorted((root / "test_amp").glob("*/*.mat"))
assert (len(train), len(test)) == (294, 546)
assert {p.parent.name for p in train} == {p.parent.name for p in test}
amp = loadmat(train[0], variable_names=["CSIamp"])["CSIamp"]
x = amp[:114, ::8].T
assert x.shape == (250, 114)
print(train[0].parent.name, x.shape)
```

The local files store `CSIamp` as `[342, 2000]`. The example shows the axis conversion before normalization. Each row of the resulting array represents one time step.

## What to cite

Dazhuo Wang et al., [CAUTION: A Robust WiFi-Based Human Authentication System via Few-Shot Open-Set Recognition](https://doi.org/10.1109/jiot.2022.3156099) (*IEEE Internet of Things Journal*, 2022).

For the prepared distribution, also cite Jianfei Yang et al., [SenseFi: A library and benchmark on deep-learning-empowered WiFi human sensing](https://doi.org/10.1016/j.patter.2023.100703) (*Patterns*, 2023).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{wang2022caution,
  author     = {Wang, Dazhuo and Yang, Jianfei and Cui, Wei and Xie, Lihua and Sun, Sumei},
  title      = {{CAUTION: A Robust WiFi-Based Human Authentication System via Few-Shot Open-Set Recognition}},
  journal    = {IEEE Internet of Things Journal},
  year       = {2022},
  volume     = {9},
  number     = {18},
  pages      = {17323--17333},
  doi        = {10.1109/jiot.2022.3156099}
}

@article{yang2023sensefi,
  author     = {Yang, Jianfei and Chen, Xinyan and Zou, Han and Lu, Chris Xiaoxuan and Wang, Dazhuo and Sun, Sumei and Xie, Lihua},
  title      = {{SenseFi: A library and benchmark on deep-learning-empowered WiFi human sensing}},
  journal    = {Patterns},
  year       = {2023},
  volume     = {4},
  number     = {3},
  pages      = {100703},
  doi        = {10.1016/j.patter.2023.100703}
}
```

</details>
