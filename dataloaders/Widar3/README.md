# Widar3.0 · Gesture recognition

[Dataset index](../../DATASETS.md) · [WiLLM 1.0](../../README.md) · [BibTeX](../../docs/datasets.bib)

## Download

Start at the [Widar3.0 project](https://tns.thss.tsinghua.edu.cn/widar3.0/) and follow **Data and code download links** to [Tsinghua Disk](https://cloud.tsinghua.edu.cn/d/2760bb9557ca4d09a74d/) or [IEEE DataPort](https://ieee-dataport.org/open-access/widar-30-wifi-based-activity-recognition-dataset). Choose the **gesture CSI** recordings. The BVP features and gait collection use different representations or tasks.

Keep the date, user directory and complete receiver filename, for example `wifi_data/widar3_raw/20181109/user1/user1-1-1-1-1-r1.dat`. These fields identify the gesture event and its receiver views. The source download and the WiLLM HDF5 file have different layouts.

## From recordings to model inputs

| Stage | WiLLM processing |
| --- | --- |
| Decode | Read Intel 5300 packets, drop empty entries, scale CSI and take amplitudes. Use the date-specific action map to convert local action numbers into the 22 classes. |
| Filter | The MATLAB path applies a Hampel filter with argument 20 to each channel, followed by wavelet denoising. The wavelet branch uses `sym6`, five levels, `sqtwolog`, soft thresholding and `sln`. The helper also contains a moving-median fallback. |
| Group | Flatten the antenna and subcarrier dimensions in MATLAB column order. The local intermediate files are 36 pairs of `all_csi_N.mat` and `action_N.mat` across 15 dates. |
| Pack | Keep traces with at least 1,000 time steps. Take the first 1,000 steps per trace, keep all 90 channels and pair the row with its action label. |
| Model input | Convert to float32, apply the fixed input scaling and training-set standardization, transpose to time × channel order, then average consecutive groups of ten steps to get `[100, 90]`. |

The source project describes approximately 258,000 instances. The figures below refer to the local processing run. The exact upstream archive version is still being checked.

The local file `wifi_data/widar_washed_denoised/widar_dataset.h5` contains `csi` of shape `[267035, 90, 1000]` and one-hot `labels` of shape `[267035, 22]`, both float32. The fixed scaling is `(x - 14.1664) / 4.5278`. The subsequent training mean and standard deviation are −0.00229311495 and 1.00031711072. The model uses zero-based class IDs.

## Split and verification

The intermediate files contain 271,033 CSI traces and 271,046 action entries. Eight pairs differ in length. A filename audit found 41 packed labels that disagree with the mapped action. The 1.0 split omits 2,544 rows in total, including these 41.

Within each date, user and action block, the split holds out a contiguous test interval and leaves five unused rows on either side. It also excludes rows near uncertain label transitions. All receivers for the same retained event stay in one partition.

| Partition | Examples | Distinct events |
| --- | ---: | ---: |
| Training | 211,585 | 35,587 |
| Test | 52,906 | 9,056 |

There are zero common event IDs. Subjects and environments can occur on both sides. Row order matters when applying split indices.

The first and last retained traces of each MAT group matched the corresponding cached HDF5 rows after scaling (72 checks). On three raw recordings, the Python and MATLAB outputs had correlations above 0.99998 in MATLAB channel order. Small numerical differences remain. These checks cover samples of the processing chain.

## Data terms

The [IEEE DataPort record](https://doi.org/10.21227/7znf-qp86) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the dataset creators, link the source and license, and describe transformations when sharing derived data. The WiLLM processing described here includes filtering, cropping, label checks, splitting, standardization and pooling. This repository contains documentation for the local data layout.

## What to cite

Zheng Yang, Yi Zhang, Guidong Zhang, Yue Zheng and Guoxuan Chi, [Widar 3.0: WiFi-based Activity Recognition Dataset](https://doi.org/10.21227/7znf-qp86) (IEEE DataPort, 2020).

The dataset authors recommend Yue Zheng et al., [Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi](https://doi.org/10.1145/3307334.3326081) (ACM MobiSys, 2019). The extended paper is Yi Zhang et al., [Widar3.0: Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi](https://doi.org/10.1109/tpami.2021.3105387) (IEEE TPAMI, 2022).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@misc{yang2020widardata,
  author     = {Yang, Zheng and Zhang, Yi and Zhang, Guidong and Zheng, Yue and Chi, Guoxuan},
  title      = {{Widar 3.0: WiFi-based Activity Recognition Dataset}},
  publisher  = {IEEE DataPort},
  year       = {2020},
  doi        = {10.21227/7znf-qp86}
}

@inproceedings{zheng2019widar,
  author     = {Zheng, Yue and Zhang, Yi and Qian, Kun and Zhang, Guidong and Liu, Yunhao and Wu, Chenshu and Yang, Zheng},
  title      = {{Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi}},
  booktitle  = {Proceedings of the 17th Annual International Conference on Mobile Systems, Applications, and Services},
  year       = {2019},
  pages      = {313--325},
  doi        = {10.1145/3307334.3326081}
}

@article{zhang2022widar,
  author     = {Zhang, Yi and Zheng, Yue and Qian, Kun and Zhang, Guidong and Liu, Yunhao and Wu, Chenshu and Yang, Zheng},
  title      = {{Widar3.0: Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi}},
  journal    = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year       = {2022},
  volume     = {44},
  number     = {11},
  pages      = {8671--8688},
  doi        = {10.1109/tpami.2021.3105387}
}
```

</details>
