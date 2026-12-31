# WiGesture

[Dataset index](../../../DATASETS.md) · [WiLLM 1.0](../../../README.md) · [BibTeX](../../../docs/datasets.bib)

## What to cite

If you use **WiGesture**, please cite the original **CSI-BERT** paper.

**[Finding the Missing Data: A BERT-Inspired Approach Against Package Loss in Wireless Sensing](https://doi.org/10.1109/INFOCOMWKSHPS61880.2024.10620769)**

**[Zijian Zhao](https://zijianzhao.netlify.app/)**, Tingwei Chen, Fanyi Meng, Hang Li, Xiaoyang Li, and **[Guangxu Zhu](https://sites.google.com/view/guangxuzhu/)**

*IEEE INFOCOM Workshops, 2024*

<details>
<summary>Copy BibTeX</summary>

```bibtex
@inproceedings{zhao2024csibert,
  author     = {Zhao, Zijian and Chen, Tingwei and Meng, Fanyi and Li, Hang and Li, Xiaoyang and Zhu, Guangxu},
  title      = {{Finding the Missing Data: A BERT-Inspired Approach Against Package Loss in Wireless Sensing}},
  booktitle  = {IEEE INFOCOM Workshops},
  year       = {2024},
  pages      = {1--6},
  doi        = {10.1109/INFOCOMWKSHPS61880.2024.10620769}
}
```

</details>

## Download

Download [WiGesture.zip](https://huggingface.co/datasets/RS2002/WiGesture/resolve/565930ad52dd52243e2db33ba5788e61f5515e66/WiGesture.zip) from [RS2002/WiGesture](https://huggingface.co/datasets/RS2002/WiGesture). The [authors’ GitHub copy](https://github.com/RS2002/CSI-BERT/tree/c27914a3c895ffc992a07a26757fd1bc4bc03918/WiGesture) has the same SHA-256 digest as this pinned archive.

```bash
curl -fL 'https://huggingface.co/datasets/RS2002/WiGesture/resolve/565930ad52dd52243e2db33ba5788e61f5515e66/WiGesture.zip' -o WiGesture.zip
echo 'acfa61c3f01a85898291fcafd6af5f5b3583ce1b65b889f077010f93dcd6ca2f  WiGesture.zip' | sha256sum -c -
unzip -q WiGesture.zip -d raw/WiGesture
```

Inside the extracted directory look for `dataset/dynamic/<person>/*.csv`.

## WiLLM input

The [upstream conversion examples](https://huggingface.co/datasets/RS2002/WiGesture/tree/565930ad52dd52243e2db33ba5788e61f5515e66/data_process_example) describe how to parse CSV recordings and form fixed-length windows. Their example uses `-1000` for missing packets. WiLLM expects prepared magnitudes in `wifi_data/AI_RAN_Datasets/WiGesture/magnitude_linear.npy` with shape `[2768, 100, 52]` in window × time × subcarrier order.

`WiGestureact` uses `action.npy` for six dynamic gestures. `WiGestureid` uses `people.npy` for eight participants. Keep the static digit collection separate. Keep one zero-based integer per row in each label file.

The local split contains 2,214 training and 554 test windows. Both tasks use the same rows. The archive contains source recordings. Reproducing the local arrays also requires the same missing-packet handling, window boundaries, row order and label mapping. The ZIP checksum only verifies the source archive.
