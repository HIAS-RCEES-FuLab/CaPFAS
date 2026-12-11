# CaPFAS

CaPFAS (Comprehensive Analysis of PFAS) is an integrated platform for comprehensive PFAS screening aligned with the OECD definition, comprising an interpretable multi-feature neural network and a downstream structural annotation module.

This repository provides the implementation of the CaPFAS model and the executable platform, including data preprocessing, feature engineering, model training, model interpretation, PFAS screening workflows, and result visualization. The source files and Python scripts for figure generation are provided to facilitate the reproduction of figures presented in the manuscript.

The data used to generate Fig. 1C (positive ionization mode) and Supplementary Fig. 1 (PFAS data from PubChem, approximately 1 GB) are available on Zenodo (https://zenodo.org/records/23618980).

The commercial mass spectrometry data underlying Supplementary Figs. 4 and 10 cannot be publicly redistributed. For access inquiries, questions, or suggestions, please contact yezhihong23@mails.ucas.ac.cn.

<img width="1391" height="725" alt="1792820605339" src="https://github.com/user-attachments/assets/b2deba6c-1f14-49d5-b44e-af1d9ef22d1f" />

---

## Spectral Libraries

The spectral databases used in this project include:

- **NIST 2020 MS/MS Library**
  - Requires a purchased license.
  - The library can be exported by following the MassFormer instructions:
  - https://github.com/Roestlab/massformer?tab=readme-ov-file#exporting-the-nist-data
    
- **NIST 2023 MS/MS Library**
  - Requires a purchased license.
  - Spectra were manually exported in small batches from the licensed library.

- **GNPS Spectral Libraries**
  - Available at:
  - https://external.gnps2.org/gnpslibrary

- **MoNA (MassBank of North America)**
  - Available at:
  - https://mona.fiehnlab.ucdavis.edu/downloads

## Hardware Requirements

CaPFAS was developed and tested on a personal computer with the following configuration:

- Operating system: Windows 11 64-bit
- Processor: Intel(R) Core(TM) Ultra 7 258V (2.20 GHz), x64-based processor
- Memory: 32.0 GB RAM (31.5 GB available)
- GPU: Not required. The current version supports CPU-based inference.
- Storage: Approximately 2 GB of free storage space is sufficient for the executable program, models, and example files.

This configuration is sufficient for CaPFAS development and routine PFAS screening workflows. Additional storage space may be required when processing user-provided MS files or large spectral libraries.

## Software Requirements

CaPFAS was developed using PyCharm 2024.3.4 with Python 3.9. The required Python dependencies are provided in the `requirements.txt` file.

The dependencies can be installed using the following command:

```bash
pip install -r requirements.txt
```

## Model Reproduction Workflow

The model reproduction workflow is organized into three main folders:

1. **Code for Data Preprocessing and Cleaning**
   
   This folder contains the scripts for raw data preprocessing and cleaning. The internal steps are explicitly labeled. Users can execute the scripts sequentially according to the provided step numbers and modify the data paths according to their local environment.

2. **Code for Data Feature Engineering**
   
   This folder contains the feature extraction and engineering scripts. Similar to the preprocessing workflow, the internal steps are labeled and should be executed sequentially after completing data preprocessing. Users only need to update the relevant data paths before running the scripts.

3. **Code for Model Training and Interpretability Analysis**
   
   This folder contains the scripts for model development and evaluation, including training and testing of the proposed model, baseline models, ablation models, and downstream model interpretability analysis.

By following the three folders in order, users can reproduce the complete model development workflow, from raw data processing and feature generation to model training, evaluation, and interpretation.

## Demo Model and Test Data

The repository provides demo models, a testing script (`Demo.py`), and experimentally acquired PFAS standard MS/MS spectra (`standard_PFAS_NEG.csv`).

Users can reproduce the model testing results by running `Demo.py` after modifying the relative file paths according to their local environment. The provided test dataset contains 396 PFAS standard MS/MS spectra, and the obtained prediction results are consistent with those reported in the manuscript.

Example output:

```text
Prediction Completed
Number of samples: 396
Number of models: 15
Ensemble accuracy: 0.8788
Output file: standard_prediction_results.csv
Total processing time: 0.06 min
```

---

## Platform

The graphical user interface of CaPFAS is shown below.

<img width="757" height="667" alt="platform" src="https://github.com/user-attachments/assets/6fc0bbeb-e83f-47a5-8585-db0e00c52f26" />

The platform consists of three main modules: **Peak Feature Mining**, **Feature Filtering**, and **Identification**.

### Peak Feature Mining Parameter Settings

This module is used for MS feature extraction and preprocessing.

- **Scan mode**
  - **DDA** is the recommended acquisition mode because each MS/MS spectrum is directly associated with its precursor ion.
  - **DIA** and **Full Scan** data are also supported. For DIA data, CaPFAS performs model prediction using the acquired window-based MS/MS spectra because precursor-specific MS/MS spectra are unavailable. For Full Scan data, where no MS/MS spectra are acquired, the model utilizes the acquired full-scan MS spectra and potential in-source fragmentation ions for prediction. However, the use of CaPFAS with DIA and Full Scan data is not recommended, as the model was primarily developed and validated using DDA-acquired spectra.

- **Ion mode**
  - Select the ionization mode according to the experimental data.
  - **The current PFAS identification model is trained for negative ion mode only**, and therefore negative mode is recommended for PFAS analysis.

- **Noise threshold**
  - Defines the intensity threshold for noise removal.
  - This parameter should be adjusted according to the performance and noise characteristics of the mass spectrometer used.

- **Reverse analysis**
  - Directly analyzes all acquired MS/MS spectra without performing peak feature extraction.

- **Extract MS/MS**
  - Extracts MS/MS spectra associated with detected features for downstream analysis.

- **Single-trace filtering**
  - Uses the OpenMS single-trace filtering algorithm to remove low-confidence features and reduce potential false-positive peaks. However, this filtering step may also inadvertently remove features corresponding to low-concentration contaminants.

- **Adduct annotation**
  - Annotates supported adduct ions according to predefined adduct rules.

### Feature Filtering

This module performs candidate screening.

- **Filtering method**
  - **PFAS ML** (default): the multi-feature CaPFAS model developed in this work.
  - Traditional screening methods are also available, including:
    - Mass defect filtering
    - Diagnostic fragment ion filtering
    - Neutral loss filtering
  - These methods can be combined using the options in **Unit Settings**.

### Identification

This module performs hierarchical compound identification.

1. **Exact mass and isotope pattern matching**.
2. **Theoretical fragment prediction and matching**.The fragmentation tree depth determines the level of theoretical fragmentation. Increasing the tree depth produces more predicted fragments for matching.
3. **MS/MS spectral matching** against reference spectra.

All matching parameters can be customized according to the analytical requirements.

### Input and Output Settings

This module is used to configure the input mass spectrometry files and the output directory.

- **Input files**
  - CaPFAS currently supports standardized **mzML** format files.
  - Click **Browse** to navigate to the directory containing the target MS files.
  - Click **Add File** to add the selected file(s) to the processing queue.

- **Output directory**
  - Click **Browse** to specify the directory for saving analysis results.

- **Run analysis**
  - After configuring all parameters, click **Start** to begin processing. The platform will automatically execute the complete workflow, including feature mining, feature filtering, compound identification, and result generation.

<img width="3884" height="2288" alt="图片1" src="https://github.com/user-attachments/assets/41cb5732-691a-4e55-ac48-425b961bdc3b" />

### Output Files

After the analysis is completed, the specified output directory will contain the following files and folders:

- **peakpicking/**: Contains the original peak-picking results for each input mass spectrometry file, with each file processed separately.

- **combined_peakpicking.csv**: Contains the combined peak-picking results from all input files.

- **feature_filter.csv**: Contains the features retained after filtering the combined peak-picking results. These features are subsequently used for compound identification.
  
- **identification_level4.csv, identification_level3.csv, and identification_level2.csv**: Contain the hierarchical compound identification results at Levels 4, 3, and 2, respectively. Identification is performed progressively based on the features retained in feature_filter.csv, with each level representing a different stage of identification.
  
- **level4_details/, level3_details/, and level2_details/**: Contain detailed identification information corresponding to the respective identification levels. Each CSV file records the detailed results for an individual feature.

### Further Processing and Manual Review

The subsequent processing of identification results can follow the example scripts for Level 2a identification provided in the Code for Level2a Identification (Example of Manual Workflow) directory. These scripts demonstrate feature filtering and extraction of detailed compound identification information. Other data processing steps, such as adduct annotation, in-source fragmentation analysis, and blank subtraction, can be performed as needed according to the specific characteristics and requirements of the dataset.

This directory also includes the input data and script required for Step 3 (manual MS/MS spectrum review). The manual review script facilitates the verification of compound identification results. Since similarity-based matching algorithms have inherent limitations and may introduce false-positive identifications, manual inspection of the sample and reference MS/MS spectra is recommended to improve identification reliability.

<img width="618" height="362" alt="Figure_1" src="https://github.com/user-attachments/assets/de218bce-7ee9-457a-9889-19fdcd574744" />

---

## Release

The GitHub Release provides a complete end-to-end analytical platform for PFAS non-target screening, spanning the entire workflow from raw mass spectrometry data to final result interpretation. https://github.com/HIAS-RCEES-FuLab/CaPFAS/releases/tag/CaPFAS-v2.0.

The release includes:

- Executable programs
- Data processing workflows
- Supporting datasets
- Large-scale PFAS structural and spectral databases

After downloading and extracting the Release package, convert the raw mass spectrometry files into mzML format using MSConvert before analysis. The following workflow illustrates the steps for launching the CaPFAS executable platform.

<img width="604" height="381" alt="image" src="https://github.com/user-attachments/assets/7eafa531-23ec-4efe-b813-b0ff6f73cb4e" />

## Note

If the application unexpectedly closes during analysis, this may be caused by excessive memory consumption when processing a large number of mass spectra simultaneously. The feature extraction process generates high-dimensional matrices using a 0.01 Da binning strategy. The resulting feature matrices require approximately 0.89 MB of memory per spectrum, excluding intermediate data and other memory overhead. Consequently, processing a large number of spectra at once may exceed the available system memory and cause the application to crash. In such cases, we recommend dividing the input data into smaller batches for analysis.
