# Baha · LOS and NLOS activity recognition

[Dataset index](../../DATASETS.md) · [WiLLM 1.0](../../README.md) · [BibTeX](../../docs/datasets.bib)

## Download

Use **Download All** on the [Mendeley Data record, version 1](https://data.mendeley.com/datasets/v38wjmz6f6/1). The [authors’ repository](https://github.com/lcsig/Dataset-for-Wi-Fi-based-human-activity-recognition-in-LOS-and-NLOS-indoor-environments) describes the collection.

## Check the data

Place the three environment directories under `wifi_data/Baha/MAT/`. An example filename is `E1/E1_S01_C01_A01_T01.mat`. Preserve the environment, subject, condition, action and trial codes. The earlier adapter used the condition and action together to define its classes.

The local `baha_processed/` directory contains derived tensors. This collection is outside the WiLLM 1.0 ten-task experiment.

## What to cite

Baha' A. Alsaify, Mahmoud M. Almazari, Rami Alazrai and Mohammad I. Daoud, [A dataset for Wi-Fi-based human activity recognition in line-of-sight and non-line-of-sight indoor environments](https://doi.org/10.1016/j.dib.2020.106534) (*Data in Brief*, 2020). Cite the [versioned dataset](https://doi.org/10.17632/v38wjmz6f6.1) as the data source.

<details>
<summary>Copy BibTeX</summary>

```bibtex
@article{alsaify2020wifi,
  author     = {Alsaify, Baha' A. and Almazari, Mahmoud M. and Alazrai, Rami and Daoud, Mohammad I.},
  title      = {{A dataset for Wi-Fi-based human activity recognition in line-of-sight and non-line-of-sight indoor environments}},
  journal    = {Data in Brief},
  year       = {2020},
  volume     = {33},
  pages      = {106534},
  doi        = {10.1016/j.dib.2020.106534}
}

@misc{alsaify2020data,
  author     = {Alsaify, Baha' A. and Almazari, Mahmoud M. and Alazrai, Rami and Aldaoud, Mohammad I.},
  title      = {{A dataset for Wi-Fi-based human activity recognition in line-of-sight and non-line-of-sight indoor environments}},
  publisher  = {Mendeley Data},
  year       = {2020},
  doi        = {10.17632/v38wjmz6f6.1}
}
```

</details>
