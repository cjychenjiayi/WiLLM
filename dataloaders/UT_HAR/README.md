# UT-HAR

[Dataset index](../../DATASETS.md) · [WiLLM 1.0](../../README.md) · [BibTeX](../../docs/datasets.bib)

## Download

Open the [SenseFi data folder](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt?usp=sharing) and select **UT_HAR**. Extract it under `wifi_data/` on Linux, preserving folder names. The [SenseFi instructions](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark#download-processed-data) show the expected archive layout. The [original project](https://github.com/ermongroup/Wifi_Activity_Recognition) documents collection and conversion.

## Check the data

```text
wifi_data/UT_HAR/
├── data/   X_train.csv  X_val.csv  X_test.csv
└── label/  y_train.csv  y_val.csv  y_test.csv
```

The prepared files contain NumPy arrays despite the `.csv` suffix. Read them with `numpy.load(path, allow_pickle=False)`. Each example has 250 time steps and 90 features. Keep the three partitions separate for training, model selection and final evaluation.

This seven-class collection is an additional resource outside the WiLLM 1.0 ten-task experiment.

## What to cite

Siamak Yousefi et al., [A Survey on Behavior Recognition Using WiFi Channel State Information](https://doi.org/10.1109/mcom.2017.1700082) (*IEEE Communications Magazine*, 2017).

For the prepared distribution, also cite Jianfei Yang et al., [SenseFi: A library and benchmark on deep-learning-empowered WiFi human sensing](https://doi.org/10.1016/j.patter.2023.100703) (*Patterns*, 2023).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{yousefi2017survey,
  author     = {Yousefi, Siamak and Narui, Hirokazu and Dayal, Sankalp and Ermon, Stefano and Valaee, Shahrokh},
  title      = {{A Survey on Behavior Recognition Using WiFi Channel State Information}},
  journal    = {IEEE Communications Magazine},
  year       = {2017},
  volume     = {55},
  number     = {10},
  pages      = {98--104},
  doi        = {10.1109/mcom.2017.1700082}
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
