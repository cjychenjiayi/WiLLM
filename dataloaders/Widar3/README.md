# Widar3.0 · Gesture recognition

[Dataset index](../../DATASETS.md) · [WiLLM 1.0](../../README.md) · [BibTeX](../../docs/datasets.bib)

## Download

Start at the [Widar3.0 project](https://tns.thss.tsinghua.edu.cn/widar3.0/) and follow **Data and code download links** to [Tsinghua Disk](https://cloud.tsinghua.edu.cn/d/2760bb9557ca4d09a74d/) or [IEEE DataPort](https://ieee-dataport.org/open-access/widar-30-wifi-based-activity-recognition-dataset). Choose the **gesture CSI** recordings. The BVP features and gait collection use different representations or tasks.

For a source check, download the 21 ZIP files in the [CSI directory](https://cloud.tsinghua.edu.cn/d/2760bb9557ca4d09a74d/?p=%2FCSI). The two date folders `20181109` and `20181121` each contain three user ZIPs. The three archives for `20181130` cover different users on the same date. Use the [upstream README](https://cloud.tsinghua.edu.cn/d/2760bb9557ca4d09a74d/files/?p=/README.pdf&dl=1) for the date-specific gesture definitions.

Keep all `.dat` files, including short recordings, when extracting. Use one folder per date, with the receiver filename inside its original user folder.

```text
wifi_data/widar3_raw/
├── 20181109/user1/user1-1-1-1-1-r1.dat
├── 20181109/user2/...
├── 20181130/user5/...
├── 20181130/user10/...
└── 20181211/user9/...
```

## Reproduce an example

Run these commands from the repository root with Python 3.10 or newer.

```bash
python -m pip install numpy PyWavelets h5py
python dataloaders/Widar3/replay.py \
  wifi_data/widar3_raw/20181109/user1/user1-1-1-1-1-r1.dat \
  --save widar-example.npy
```

The script processes the complete capture on CPU, crops it to 1,000 time steps and saves a float32 amplitude matrix of shape `[90, 1000]`. Choose a new output filename.

To classify the saved array, install the model dependencies and supply the checkpoint directory described in [Using WiLLM](../../README.md#using-willm).

```bash
python willm.py --model ./WiLLM-1.0 --task Widar3 --input widar-example.npy
```

## Build the WiLLM HDF5

Download and extract the **complete** gesture collection as above. Run these commands from the Git repository root. Use Python 3.10 or later and a filesystem with hard-link support. Allow at least 91 GiB of free space for the new file, in addition to the raw captures. A local SSD reduces repeated reads from shared storage.

```bash
python -m pip install numpy PyWavelets h5py
python dataloaders/Widar3/check_source.py wifi_data/widar3_raw --workers 4
c++ -std=c++17 -O3 -fPIC -shared dataloaders/Widar3/hampel.cpp -o widar_hampel.so
python dataloaders/Widar3/build.py wifi_data/widar3_raw wifi_data/widar3-v1.h5 \
  --workers 4 --hampel-lib ./widar_hampel.so
```

Add `--verbose` to either Python command for progress by group or block. On Linux, the optional C++ filter accelerates the Hampel step. For NumPy, skip compilation and omit `--hampel-lib ./widar_hampel.so`. Choose a new output path. The [builder](build.py) verifies filenames, decodes the captures in order and publishes the completed HDF5 file.

The builder reads each label from the corresponding recording’s filename. Use the two stored index arrays to select rows from `csi` and `labels`.

| HDF5 key | Shape | Contents |
| --- | --- | --- |
| `csi` | [267035, 90, 1000] | Unscaled float32 amplitudes in channel × time order |
| `labels` | [267035, 22] | One-hot float32 classes |
| `split/train` | [211585] | Zero-based training row indices |
| `split/test` | [52906] | Zero-based test row indices |

The bundled `dataloaders/Widar3/split.npz` stores the same two partitions. The builder checks both index hashes and rejects overlap between receiver views of a gesture. Read one training example without loading the full array into memory.

```py
import h5py

with h5py.File("wifi_data/widar3-v1.h5", "r") as data:
    row = int(data["split/train"][0])
    x = data["csi"][row]
    label = int(data["labels"][row].argmax())
    print(row, x.shape, label)
```

### Check the split and run inference

The first command checks all labels against the source filenames and tests event separation. Expect an empty `label_mismatches` list, `shared_events` of 0 and `retained_mismatches` of 0 for a new build.

```bash
python dataloaders/Widar3/audit.py wifi_data/widar3_raw wifi_data/widar3-v1.h5 \
  --labels-only --split dataloaders/Widar3/split.npz
```

With [local WiLLM checkpoints](../../README.md#using-willm), run the joint model and the fine-tuned model on the same 52,906 test rows. The first pass builds a cache of standardized, pooled test inputs of about 1.8 GiB. The second pass reuses it when the file, preprocessing settings and device match. Omit `--device cuda` on CPU.

```bash
python -m scripts.evaluate_widar --model ./WiLLM-1.0 --data wifi_data/widar3-v1.h5 \
  --cache .willm-cache --device cuda
python -m scripts.evaluate_widar --model ./WiLLM-1.0 --data wifi_data/widar3-v1.h5 \
  --cache .willm-cache --device cuda --finetuned
```

## Verify a collection

[check_source.py](check_source.py) reads every local capture. For each date and user, it computes a digest of sorted filename, byte count and CRC-32 triples and compares it with the corresponding ZIP directory digest in [sources.json](sources.json).

```bash
python dataloaders/Widar3/check_source.py wifi_data/widar3_raw --workers 4
```

To compare against an existing WiLLM HDF5 file, start with one record. Omit `--limit 1` for a full scan. The [audit](audit.py) reports signal and label differences separately.

```bash
python dataloaders/Widar3/audit.py wifi_data/widar3_raw \
  wifi_data/widar3-v1.h5 --limit 1
```

For a separate label check, use `--labels-only`. With a local split file, append `--split path/to/split.npz`. The file must contain `train` and `test` arrays of zero-based HDF5 row indices. This reports the number of mismatches in retained rows and checks for receiver views of the same event across partitions.

```bash
python dataloaders/Widar3/audit.py wifi_data/widar3_raw \
  wifi_data/widar3-v1.h5 --labels-only
```

For a full scan on Linux, the optional [C++ filter](hampel.cpp) speeds up the default NumPy implementation. Memory use depends on the HDF5 chunk size and worker count.

```bash
c++ -std=c++17 -O3 -fPIC -shared dataloaders/Widar3/hampel.cpp -o widar_hampel.so
python dataloaders/Widar3/audit.py wifi_data/widar3_raw \
  wifi_data/widar3-v1.h5 \
  --workers 4 --hampel-lib ./widar_hampel.so
```

The [reference implementation](replay.py) restores physical receiver order from each packet’s antenna map. The Hampel window extends up to 20 samples in either direction and shortens at the boundaries. Its scale is `1 / Φ⁻¹(0.75)`. The wavelet threshold uses the combined length of the approximation and detail coefficients. The action map varies by date and sometimes by user. Lookup uses one-based local gesture IDs and returns a zero-based class index.

## From recordings to model inputs

| Stage | WiLLM processing |
| --- | --- |
| Decode | Read Intel 5300 packets, drop empty entries, scale CSI and take amplitudes. Use the date-specific action map to convert local action numbers into the 22 classes. |
| Filter | The MATLAB path applies a Hampel filter with argument 20 to each channel, followed by wavelet denoising. The wavelet branch uses `sym6`, five levels, `sqtwolog`, soft thresholding and `sln`. The Python replay uses wavelet denoising throughout. |
| Group | Flatten the antenna and subcarrier dimensions in MATLAB column order. The MATLAB pipeline produces 36 pairs of `all_csi_N.mat` and `action_N.mat` across 15 dates. |
| Pack | Keep traces with at least 1,000 time steps. Take the first 1,000 steps per trace, keep all 90 channels and pair the row with its action label. |
| Model input | Convert to float32, apply the fixed input scaling and training-set standardization, transpose to time × channel order, then average consecutive groups of ten steps to get `[100, 90]`. |

The 21 ZIP directories list 271,050 gesture captures. 4,015 contain fewer than 1,000 complete packets of 215 bytes each. The remaining 267,035 recordings determine the row order in the packed file.

The reference HDF5 file contains `csi` of shape `[267035, 90, 1000]` and one-hot `labels` of shape `[267035, 22]`, both float32. The fixed scaling is `(x - 14.1664) / 4.5278`. The subsequent training mean and standard deviation are −0.00229311495 and 1.00031711072. The model uses zero-based class IDs.

## Split and verification

Within each date, user and action block, the split holds out a contiguous test interval with a five-row gap on each side. All receivers for the same event stay together.

| Partition | Examples | Distinct events |
| --- | ---: | ---: |
| Training | 211,585 | 35,587 |
| Test | 52,906 | 9,056 |

The split separates gesture events. Subjects and environments can appear in both sets. Apply the indices in the builder’s row order.

## Data terms

The [IEEE DataPort record](https://doi.org/10.21227/7znf-qp86) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the dataset creators, link the source and license, and describe transformations when sharing derived data. The WiLLM processing described here includes filtering, cropping, label checks, splitting, standardization and pooling. The repository includes replay tools and group metadata. Download the captures from the authors.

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
