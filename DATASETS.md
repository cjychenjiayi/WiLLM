# WiLLM 1.0 dataset guide

[Project overview](README.md) · [All BibTeX entries](docs/datasets.bib) · [Dataset directories](dataloaders/README.md)

Start with [NTU-Fi HAR](dataloaders/NTU_Datasets/HAR/README.md). It has six classes, separate train and test folders, and a short Python check that reads a sample without model weights.

## Citing WiCount, WiFall and WiGesture

These three datasets cover five WiLLM tasks. Please cite the original paper for each dataset you use. **[Zijian Zhao](https://zijianzhao.netlify.app/)** and **[Guangxu Zhu](https://sites.google.com/view/guangxuzhu/)** coauthored all three papers. The [AI-RAN collection guide](dataloaders/AI_RAN_Datasets/README.md) links each task to its paper and BibTeX.

## Eight sources for ten tasks

Click a dataset name for the exact file layout, sample counts and citation. The download column links to the original providers. WiFall and WiGesture each supply two tasks.

| Dataset guide | Get the data | Select | Cite |
| --- | --- | --- | --- |
| [NTU-Fi HAR](dataloaders/NTU_Datasets/HAR/README.md) | [SenseFi Drive](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt?usp=sharing) | `NTU-Fi_HAR` | [Yang et al., EfficientFi](https://doi.org/10.1109/JIOT.2021.3139958) |
| [NTU-Fi HumanID](dataloaders/NTU_Datasets/HumanID/README.md) | [SenseFi Drive](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt?usp=sharing) | `NTU-Fi-HumanID` | [Wang et al., CAUTION](https://doi.org/10.1109/JIOT.2022.3156099) |
| [RF-Net](dataloaders/RFNet/README.md) | [RF-Net Drive](https://drive.google.com/drive/folders/1Ns2rEi0VAX2h-At4cb7Ll-3bjXKhjgPM?usp=sharing) | 100-scenario X and Y tensors | [Ding et al., RF-Net](https://doi.org/10.1145/3384419.3430735) |
| [XRF55](dataloaders/XRF55_repo/README.md) | [Project downloads](https://aiotgroup.github.io/XRF55/) | Prepared WiFi arrays, both parts | [Wang et al., XRF55](https://doi.org/10.1145/3643543) |
| [WiCount](dataloaders/AI_RAN_Datasets/WiCount/README.md) | [Hugging Face](https://huggingface.co/datasets/RS2002/WiCount/tree/main) | `WiCount.zip` | **[Zhao et al., CSI-BERT2](https://doi.org/10.1109/TMC.2025.3640420)** |
| [WiFall](dataloaders/AI_RAN_Datasets/WiFall/README.md) | [Hugging Face](https://huggingface.co/datasets/RS2002/WiFall/tree/main) | `WiFall.zip` | **[Zhao et al., KNN-MMD](https://doi.org/10.1109/TMC.2025.3644902)** |
| [WiGesture](dataloaders/AI_RAN_Datasets/WiGesture/README.md) | [Hugging Face](https://huggingface.co/datasets/RS2002/WiGesture/tree/main) | `WiGesture.zip`, dynamic recordings | **[Zhao et al., CSI-BERT](https://doi.org/10.1109/INFOCOMWKSHPS61880.2024.10620769)** |
| [Widar3.0](dataloaders/Widar3/README.md) | [Tsinghua](https://tns.thss.tsinghua.edu.cn/widar3.0/) | Gesture CSI, original `.dat` files | [Zheng et al., MobiSys](https://doi.org/10.1145/3307334.3326081) · [DataPort](https://doi.org/10.21227/7znf-qp86) |

When using prepared NTU-Fi or UT-HAR files, also cite [Yang et al., SenseFi](https://doi.org/10.1016/j.patter.2023.100703).

## What the downloads contain

- **Prepared inputs** · NTU-Fi supplies MATLAB files with their original splits. RF-Net supplies feature and label tensors.
- **Prepared samples** · The XRF55 WiFi files require packing in a consistent row order.
- **Source recordings** · The three AI-RAN guides provide versioned archive URLs and SHA-256 checks. The authors distribute CSV recordings. WiLLM uses derived magnitude windows. The Widar3 guide traces raw packets through filtering, packing and temporal pooling.

The split counts on the [homepage](README.md#datasets-and-splits) describe the local 1.0 experiment. Matching those counts alone does not establish the same row order, window boundaries or partition membership. The [Widar3 build instructions](dataloaders/Widar3/README.md#build-the-willm-hdf5) use the included row indices. Other dataset splits and derived arrays are separate from this repository.

## Additional datasets

These four collections are documented separately from the ten-task experiment.

| Dataset guide | Get the data | Cite |
| --- | --- | --- |
| [UT-HAR](dataloaders/UT_HAR/README.md) | [SenseFi Drive](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt?usp=sharing) | [Yousefi et al.](https://doi.org/10.1109/MCOM.2017.1700082) |
| [SignFi](dataloaders/SignFi/README.md) | [SignFi files and terms](https://github.com/yongsen/SignFi#files) | [Ma et al.](https://doi.org/10.1145/3191755) |
| [Baha](dataloaders/Baha/README.md) | [Mendeley Data](https://data.mendeley.com/datasets/v38wjmz6f6/1) | [Alsaify et al.](https://doi.org/10.1016/j.dib.2020.106534) |
| [Twente six activities](dataloaders/Brinkle/README.md) | [4TU.ResearchData](https://doi.org/10.4121/uuid:42bffa4c-113c-46eb-84a1-c87b6a31a99f) | Jeroen Klein Brinke, 2019 |

Each provider sets its own access and reuse terms. The WiLLM software license covers the repository code.
