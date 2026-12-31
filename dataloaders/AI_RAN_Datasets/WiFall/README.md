# WiFall

[Dataset index](../../../DATASETS.md) · [WiLLM 1.0](../../../README.md) · [BibTeX](../../../docs/datasets.bib)

## What to cite

If you use **WiFall**, please cite the original **KNN-MMD** paper.

**[KNN-MMD: Cross Domain Wireless Sensing via Local Distribution Alignment](https://doi.org/10.1109/tmc.2025.3644902)**

**[Zijian Zhao](https://zijianzhao.netlify.app/)**, Zhijie Cai, Tingwei Chen, Xiaoyang Li, Hang Li, Qimei Chen, and **[Guangxu Zhu](https://sites.google.com/view/guangxuzhu/)**

*IEEE Transactions on Mobile Computing, 2026*

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{zhao2026knnmmd,
  author     = {Zhao, Zijian and Cai, Zhijie and Chen, Tingwei and Li, Xiaoyang and Li, Hang and Chen, Qimei and Zhu, Guangxu},
  title      = {{KNN-MMD: Cross Domain Wireless Sensing via Local Distribution Alignment}},
  journal    = {IEEE Transactions on Mobile Computing},
  year       = {2026},
  volume     = {25},
  number     = {6},
  pages      = {8093--8110},
  doi        = {10.1109/tmc.2025.3644902}
}
```

</details>

## Download

Download [WiFall.zip](https://huggingface.co/datasets/RS2002/WiFall/resolve/c55c8c70d6c945e7ee81034ed6c7ee7c0b4199de/WiFall.zip) from [RS2002/WiFall](https://huggingface.co/datasets/RS2002/WiFall). The [authors’ GitHub copy](https://github.com/RS2002/KNN-MMD/tree/2f0e1e9e71d5fdc3396d74a68a7d928a8bf61173/WiFall) has the same SHA-256 digest as this pinned archive.

```bash
curl -fL 'https://huggingface.co/datasets/RS2002/WiFall/resolve/c55c8c70d6c945e7ee81034ed6c7ee7c0b4199de/WiFall.zip' -o WiFall.zip
echo '3a39d71aac6eaf8f37414c5d675323297e461b288bf4e70f8f42a9f6b94b5485  WiFall.zip' | sha256sum -c -
unzip -q WiFall.zip -d raw/WiFall
```

Inside the extracted directory look for `WiFall/<person>/<action>/*.csv`.

## WiLLM input

The [upstream conversion examples](https://huggingface.co/datasets/RS2002/WiFall/tree/c55c8c70d6c945e7ee81034ed6c7ee7c0b4199de/data_process_example) describe how to parse CSV recordings and form fixed-length windows. Their example uses `-1000` for missing packets. WiLLM expects prepared magnitudes in `wifi_data/AI_RAN_Datasets/WiFall/magnitude_linear.npy` with shape `[1762, 100, 52]` in window × time × subcarrier order.

`WiFallact` uses `action.npy` for five actions. `WiFallid` uses `people.npy` for ten participants. Keep one zero-based integer per row in each label file.

The local split contains 1,414 training and 348 test windows. Both tasks use the same rows. Windows connected by shared frames stay together in one of 200 groups, with 160 groups assigned to training and 40 to testing. The archive contains source recordings. Reproducing the local arrays also requires the same missing-packet handling, window boundaries, row order and label mapping. The ZIP checksum only verifies the source archive.
