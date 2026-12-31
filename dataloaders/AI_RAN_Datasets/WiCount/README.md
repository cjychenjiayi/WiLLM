# WiCount

[Dataset index](../../../DATASETS.md) · [WiLLM 1.0](../../../README.md) · [BibTeX](../../../docs/datasets.bib)

## What to cite

If you use **WiCount**, please cite the original **CSI-BERT2** paper.

**[CSI-BERT2: A BERT-Inspired Framework for Efficient CSI Prediction and Classification in Wireless Communication and Sensing](https://doi.org/10.1109/tmc.2025.3640420)**

**[Zijian Zhao](https://zijianzhao.netlify.app/)**, Fanyi Meng, Zhonghao Lyu, Hang Li, Xiaoyang Li, and **[Guangxu Zhu](https://sites.google.com/view/guangxuzhu/)**

*IEEE Transactions on Mobile Computing, 2026*

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{zhao2026csibert2,
  author     = {Zhao, Zijian and Meng, Fanyi and Lyu, Zhonghao and Li, Hang and Li, Xiaoyang and Zhu, Guangxu},
  title      = {{CSI-BERT2: A BERT-Inspired Framework for Efficient CSI Prediction and Classification in Wireless Communication and Sensing}},
  journal    = {IEEE Transactions on Mobile Computing},
  year       = {2026},
  volume     = {25},
  number     = {5},
  pages      = {7241--7257},
  doi        = {10.1109/tmc.2025.3640420}
}
```

</details>

## Download

Download [WiCount.zip](https://huggingface.co/datasets/RS2002/WiCount/resolve/d2b848ab26bf971a0915a9b8ab64a052d3088988/WiCount.zip) from [RS2002/WiCount](https://huggingface.co/datasets/RS2002/WiCount). The [authors’ GitHub copy](https://github.com/RS2002/CSI-BERT2/tree/4336889f8311c4ffcde4e65fe8103f3f15d1af83/WiCount) has the same SHA-256 digest as this pinned archive.

```bash
curl -fL 'https://huggingface.co/datasets/RS2002/WiCount/resolve/d2b848ab26bf971a0915a9b8ab64a052d3088988/WiCount.zip' -o WiCount.zip
echo 'd578ba4ec4d64ef7089e0fa5c8b47498a76fce5f7d32fb7c7f7f994235915ae1  WiCount.zip' | sha256sum -c -
unzip -q WiCount.zip -d raw/WiCount
```

Inside the extracted directory look for `data/<count>/*.csv`.

## WiLLM input

The [upstream conversion examples](https://huggingface.co/datasets/RS2002/WiCount/tree/d2b848ab26bf971a0915a9b8ab64a052d3088988/data_process_example) describe how to parse CSV recordings and form fixed-length windows. Their example uses `-1000` for missing packets. WiLLM expects prepared magnitudes in `wifi_data/AI_RAN_Datasets/WiCount/magnitude_linear.npy` with shape `[780, 100, 52]` in window × time × subcarrier order.

`WiCount` uses `people.npy` for four count classes. The target is the number of people in the room. Keep one zero-based integer per row in each label file.

The local split contains 624 training and 156 test windows. The archive contains source recordings. Reproducing the local arrays also requires the same missing-packet handling, window boundaries, row order and label mapping. The ZIP checksum only verifies the source archive.
