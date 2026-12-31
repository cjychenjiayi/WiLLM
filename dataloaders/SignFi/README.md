# SignFi

[Dataset index](../../DATASETS.md) · [WiLLM 1.0](../../README.md) · [BibTeX](../../docs/datasets.bib)

## Download

Review the [authors’ terms of use](https://github.com/yongsen/SignFi#terms-of-use-for-signfi-dataset), then select a MATLAB file from the [SignFi file table](https://github.com/yongsen/SignFi#files). For a lab downlink example choose `dataset_lab_276_dl.mat` (5,520 instances).

## Check the data

Keep the original filename, for example `wifi_data/SignFi/dataset_lab_276_dl.mat`. The upstream file table also lists the lab uplink, home and multi-user 150-sign collections. Record the selected environment, link direction and vocabulary before combining files.

The WiLLM data preparation experiment used CSI magnitudes and one class ID per sample. The local `all_processed.npz` is a conversion output. SignFi is outside the WiLLM 1.0 ten-task experiment.

## What to cite

Yongsen Ma, Gang Zhou, Shuangquan Wang, Hongyang Zhao and Woosub Jung, [SignFi: Sign Language Recognition Using WiFi](https://doi.org/10.1145/3191755) (Proc. ACM IMWUT, 2018).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{ma2018signfi,
  author     = {Ma, Yongsen and Zhou, Gang and Wang, Shuangquan and Zhao, Hongyang and Jung, Woosub},
  title      = {{SignFi: Sign Language Recognition Using WiFi}},
  journal    = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  year       = {2018},
  volume     = {2},
  number     = {1},
  pages      = {1--21},
  doi        = {10.1145/3191755}
}
```

</details>
