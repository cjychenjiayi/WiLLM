# NTU-Fi HAR

[Dataset index](../../../DATASETS.md) · [WiLLM 1.0](../../../README.md) · [BibTeX](../../../docs/datasets.bib)

## Download

Open the [SenseFi data folder](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt?usp=sharing) and select **NTU-Fi_HAR**. Extract it under `wifi_data/` on Linux, preserving folder names. The [SenseFi instructions](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark#download-processed-data) show the expected archive layout.

## Check the data

```text
wifi_data/NTU-Fi_HAR/
├── train_amp/<class>/*.mat
└── test_amp/<class>/*.mat
```

WiLLM uses **NTUHAR** with 936 training and 264 test files. The six class folders are `box`, `circle`, `clean`, `fall`, `run` and `walk`. Keep the supplied split and use the training directory's class map for both partitions.

The following check needs SciPy. It reads one training example and counts the two sets without changing any files.

```python
from pathlib import Path
from scipy.io import loadmat

root = Path("wifi_data/NTU-Fi_HAR")
train = sorted((root / "train_amp").glob("*/*.mat"))
test = sorted((root / "test_amp").glob("*/*.mat"))
assert (len(train), len(test)) == (936, 264)
assert {p.parent.name for p in train} == {p.parent.name for p in test}
amp = loadmat(train[0], variable_names=["CSIamp"])["CSIamp"]
x = amp[:114, ::8].T
assert x.shape == (250, 114)
print(train[0].parent.name, x.shape)
```

The local files store `CSIamp` as `[342, 2000]`. The example shows the axis conversion before normalization. Each row of the resulting array represents one time step.

## Prepare the homepage example

For the WiLLM 1.0 joint checkpoint, continue from the check above. The first transformation uses the fixed NTU input scale. The second uses the mean and standard deviation fitted on the 936 training examples. The same constants apply to every test file.

```python
sample = test[0]
amp = loadmat(sample, variable_names=["CSIamp"])["CSIamp"]
scaled = ((amp[:114, ::8] - 42.3199) / 4.9802).astype("float32")
x = ((scaled - (-0.24395795395741096)) / 1.0825297107058791).T[None]
assert x.shape == (1, 250, 114)
print(sample.name, x.shape)
```

The reference run fed this input to the `NTUHAR` task. The largest of six logits selected class 0 for `box16.mat`. Running the input check only requires SciPy and the extracted data.

## What to cite

Jianfei Yang et al., [EfficientFi: Toward Large-Scale Lightweight WiFi Sensing via CSI Compression](https://doi.org/10.1109/jiot.2021.3139958) (*IEEE Internet of Things Journal*, 2022).

For the prepared distribution, also cite Jianfei Yang et al., [SenseFi: A library and benchmark on deep-learning-empowered WiFi human sensing](https://doi.org/10.1016/j.patter.2023.100703) (*Patterns*, 2023).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{yang2022efficientfi,
  author     = {Yang, Jianfei and Chen, Xinyan and Zou, Han and Wang, Dazhuo and Xu, Qianwen and Xie, Lihua},
  title      = {{EfficientFi: Toward Large-Scale Lightweight WiFi Sensing via CSI Compression}},
  journal    = {IEEE Internet of Things Journal},
  year       = {2022},
  volume     = {9},
  number     = {15},
  pages      = {13086--13095},
  doi        = {10.1109/jiot.2021.3139958}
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
