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

Run from the repository root with Python 3.10 or newer. The first command below installs the dependencies for the local replay tools.

```bash
python -m pip install numpy PyWavelets h5py
python dataloaders/Widar3/replay.py \
  wifi_data/widar3_raw/20181109/user1/user1-1-1-1-1-r1.dat \
  --save widar-example.npy
```

The output is a float32 amplitude matrix of shape `[90, 1000]`. The script requires a new output filename. It processes the complete capture before cropping. No model, GPU or MATLAB installation is needed.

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

The compiler command targets Linux. To use the pure NumPy path, skip compilation and omit `--hampel-lib ./widar_hampel.so`. The source check reads each file once. The [builder](build.py) then checks the retained filenames, decodes full captures and writes the output in order. It refuses an existing output path. It publishes the final filename only after the file closes successfully.

The HDF5 file contains four datasets. Preserve the row order and use the provided indices. Labels come from the same filename as each signal. The 41 historical class errors described below are corrected. The original 1.0 split still excludes those rows.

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

With the [inference dependencies and weights](../../README.md#using-willm) installed, run the joint model and the fine-tuned model on the same 52,906 test rows. The first pass builds a cache of standardized, pooled test inputs of about 1.8 GiB. The second pass reuses it when the file, preprocessing settings and device match. Omit `--device cuda` on CPU.

```bash
python evaluate_widar.py --model ./WiLLM-1.0 --data wifi_data/widar3-v1.h5 \
  --cache .willm-cache --device cuda
python evaluate_widar.py --model ./WiLLM-1.0 --data wifi_data/widar3-v1.h5 \
  --cache .willm-cache --device cuda --finetuned
```

## Verify a collection

[check_source.py](check_source.py) reads every local capture. For each date and user, it computes a digest of sorted filename, byte count and CRC-32 triples and compares it with the corresponding ZIP directory digest in [sources.json](sources.json). This comparison uses the ZIP entries, so extracting under a different top-level directory is fine.

```bash
python dataloaders/Widar3/check_source.py wifi_data/widar3_raw --workers 4
```

To compare against an existing WiLLM HDF5 file, start with one record. Omit `--limit 1` for a full scan. The [audit](audit.py) reports signal differences and label mismatches separately. It leaves the source and packed files unchanged.

```bash
python dataloaders/Widar3/audit.py wifi_data/widar3_raw \
  wifi_data/widar_washed_denoised/widar_dataset.h5 --limit 1
```

For a separate label check, use `--labels-only`. With a local split file, append `--split path/to/split.npz`. The file must contain `train` and `test` arrays of zero-based HDF5 row indices. This reports the number of mismatches in retained rows and checks for receiver views of the same event across partitions.

```bash
python dataloaders/Widar3/audit.py wifi_data/widar3_raw \
  wifi_data/widar_washed_denoised/widar_dataset.h5 --labels-only
```

For a full scan on Linux, the optional [C++ filter](hampel.cpp) keeps a sorted window as it advances through each channel. Build it locally and give the audit its path. The default NumPy filter works without a compiler. A full scan reads all retained captures and the packed file. One block of 4,173 packed rows takes about 1.4 GiB of memory before temporary arrays and worker processes.

```bash
c++ -std=c++17 -O3 -fPIC -shared dataloaders/Widar3/hampel.cpp -o widar_hampel.so
python dataloaders/Widar3/audit.py wifi_data/widar3_raw \
  wifi_data/widar_washed_denoised/widar_dataset.h5 \
  --workers 4 --hampel-lib ./widar_hampel.so
```

The [reference implementation](replay.py) restores physical receiver order from each packet’s antenna map. The Hampel window extends up to 20 samples in either direction and shortens at the boundaries. Its scale is `1 / Φ⁻¹(0.75)`. The wavelet threshold uses the combined length of the approximation and detail coefficients. The action map varies by date and sometimes by user. Lookup uses one-based local gesture IDs and returns a zero-based class index.

## From recordings to model inputs

| Stage | WiLLM processing |
| --- | --- |
| Decode | Read Intel 5300 packets, drop empty entries, scale CSI and take amplitudes. Use the date-specific action map to convert local action numbers into the 22 classes. |
| Filter | The MATLAB path applies a Hampel filter with argument 20 to each channel, followed by wavelet denoising. The wavelet branch uses `sym6`, five levels, `sqtwolog`, soft thresholding and `sln`. The Python replay uses wavelet denoising throughout. |
| Group | Flatten the antenna and subcarrier dimensions in MATLAB column order. The local intermediate files are 36 pairs of `all_csi_N.mat` and `action_N.mat` across 15 dates. |
| Pack | Keep traces with at least 1,000 time steps. Take the first 1,000 steps per trace, keep all 90 channels and pair the row with its action label. |
| Model input | Convert to float32, apply the fixed input scaling and training-set standardization, transpose to time × channel order, then average consecutive groups of ten steps to get `[100, 90]`. |

The 21 ZIP directories list 271,050 gesture captures. 4,015 contain fewer than 1,000 complete packets of 215 bytes each. The remaining 267,035 recordings determine the row order in the packed file.

The historical WiLLM file `wifi_data/widar_washed_denoised/widar_dataset.h5` contains `csi` of shape `[267035, 90, 1000]` and one-hot `labels` of shape `[267035, 22]`, both float32. The fixed scaling is `(x - 14.1664) / 4.5278`. The subsequent training mean and standard deviation are −0.00229311495 and 1.00031711072. The model uses zero-based class IDs.

## Split and verification

The intermediate files contain 271,033 CSI traces and 271,046 action entries. Eight groups retained 13 extra labels after removing traces with fewer than 50 packets. The resulting offset changed the class on 41 packed rows near gesture transitions. All 41 fall within the 2,544 rows excluded by the 1.0 split. The reference reader maps each label from the same filename as the signal.

Within each date, user and action block, the split holds out a contiguous test interval and leaves five unused rows on either side. It also excludes rows near uncertain label transitions. All receivers for the same retained event stay in one partition.

| Partition | Examples | Distinct events |
| --- | ---: | ---: |
| Training | 211,585 | 35,587 |
| Test | 52,906 | 9,056 |

There are zero common event IDs. Subjects and environments can occur on both sides. Row order matters when applying split indices.

### Replay results

The WiLLM 1.0 audit compared each recording in packing order. It checked both the historical amplitudes after fixed scaling and the inputs after training-set standardization and temporal pooling.

| Check | Result |
| --- | --- |
| Local captures against the 21 ZIP directories | 271,050 matched by date, user, filename, byte count and CRC-32 |
| Source files with a unique matching HDF5 row | 267,035 of 267,035 retained files |
| Original float32 amplitudes before scaling | 266,955 rows matched bit for bit. The other 80 each had one value differ by one float32 step |
| Packed rows after fixed scaling | 266,957 of 267,035 matched exactly |
| Individual float32 values after fixed scaling | 78 differences out of 24,033,150,000 values, maximum absolute difference 4.77 × 10⁻⁷ |
| Pooled inputs after rebuilding from raw captures | 22 training values and 7 test values changed, maximum absolute difference 2.39 × 10⁻⁷ |
| Labels on the 264,491 retained rows | 0 mismatches |
| Predictions on the 52,906 test rows | 0 class changes for the joint checkpoint and 0 for the fine-tuned checkpoint |

We checked the 80 affected recordings and all 41 label discrepancies against the MATLAB intermediates. The two sets were disjoint. Two amplitude differences disappeared after fixed scaling. The maximum absolute error before scaling was 1.91 × 10⁻⁶. Every pair of different stored rows differed by more than 0.001 on at least one of eight fixed coordinates, which rules out another match within that error bound. For the end-to-end check, we rebuilt the HDF5 file from raw data, verified the hash of every signal against the independent Python replay, and ran both exported classifiers on the held-out rows. Neither checkpoint changed any predicted class relative to its original evaluation.

The full replay used a rolling C++ Hampel filter. The NumPy and C++ filters produced identical float32 outputs in a sample of 155 recordings. It covered all 36 groups, the 78 records with differences after scaling and all 41 label discrepancies. On one warmed recording per group, single-process reconstruction took 7.33 seconds with NumPy and 0.95 seconds with the C++ filter in total. These timings cover reading, decoding, filtering, denoising and cropping. The audit used NumPy 2.4.2, PyWavelets 1.8.0 and h5py 3.15.1. Exact rounding can vary by platform.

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
