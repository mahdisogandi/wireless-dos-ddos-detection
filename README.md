# Wireless DoS/DDoS Attack Detection Using Machine Learning

A machine learning-based approach for detecting and classifying Denial-of-Service (DoS) and Distributed Denial-of-Service (DDoS) attacks using wireless network traffic and radio-layer measurements from a 5G Open RAN dataset.

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Problem Formulation](#problem-formulation)
- [Features and Preprocessing](#features-and-preprocessing)
- [Machine Learning Models](#machine-learning-models)
- [Project Architecture](#project-architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Running the Experiments](#running-the-experiments)
- [Experimental Results](#experimental-results)
- [Feature Importance and Ablation](#feature-importance-and-ablation)
- [Additional Analysis](#additional-analysis)
- [Results and Outputs](#results-and-outputs)
- [Methodology and Limitations](#methodology-and-limitations)
- [Reproducibility](#reproducibility)
- [Future Improvements](#future-improvements)
- [References](#references)

---

## Overview

Denial-of-Service attacks are a significant threat to network availability. These attacks attempt to disrupt legitimate services by overwhelming network resources or exploiting communication protocols.

This project investigates the use of supervised machine learning algorithms to identify malicious network behavior using lower-layer measurements collected from a 5G Open Radio Access Network (Open RAN) environment.

The project evaluates two classification tasks:

1. **Binary classification:** Distinguishing DoS/DDoS traffic from all other traffic.
2. **Multiclass classification:** Classifying traffic into four categories: Benign, DoS, DDoS, and Other Attack.

The implementation includes dataset auditing, preprocessing, grouped data splitting, model training, cross-validation, feature importance analysis, statistical testing, and visualization.

## Project Objectives

The main objectives are:

- Analyze and understand the structure and quality of the dataset.
- Identify relevant radio-layer and traffic-related features.
- Develop a reusable preprocessing and validation pipeline.
- Train and evaluate multiple machine learning classifiers.
- Compare binary and multiclass classification performance.
- Investigate the contribution of individual features and feature groups.
- Analyze DoS misclassification patterns, particularly Slowloris attacks.
- Evaluate model stability through grouped cross-validation.
- Produce reproducible experimental results and visualizations.

## Dataset

This project uses the **Lower Layer dataset** from the NetsLab-5GORAN-IDD dataset.

Dataset sources:

- Project page: https://netslab.ucd-cs.ie/netslab-datasets/netslab-5goran-idd/
- Dataset repository: https://zenodo.org/records/18923275

### Dataset characteristics

| Property             |               Value |
| -------------------- | ------------------: |
| Dataset format       |              SQLite |
| Database file        | Lower_Layer_Data.db |
| Main table           |    lower_layer_data |
| Total records        |              45,244 |
| Total columns        |                  25 |
| Unique timestamps    |              31,550 |
| Attack categories    |                   6 |
| Attack subcategories |                  19 |
| Duplicate rows       |                   0 |

The dataset contains measurements associated with lower-layer wireless communication, including radio signal quality, modulation-related information, and uplink/downlink traffic measurements.

### Attack categories

The original dataset contains the following categories:

- Benign
- DoS
- DDoS
- Probe
- Web Attacks
- BruteForce

The original attack subcategories include different attack patterns, such as:

- DoS_UDP
- DoS_SYN
- DoS_ACK
- DoS_ICMP
- DoS_Slowloris
- DDoS_UDP
- DDoS_SYN
- DDoS_ACK
- DDoS_ICMP
- DDoS_Slowloris
- Probe_PortScan
- Probe_OsFingerprinting
- BruteForce_SSH
- BruteForce_FTP
- Web_HTTP_Bruteforce
- Web_XSS
- Web_SQL_Injection
- Web_Directory_Bruteforce

The original dataset contains 45,244 records distributed across these categories.

**Important:** Although this project focuses on wireless network attack detection, the experiments use a 5G Open RAN dataset. The results should not be interpreted as direct validation on Wi-Fi (IEEE 802.11) networks.

## Problem Formulation

Two classification tasks are defined.

### 1. Binary Classification

The binary task identifies whether a record belongs to a DoS/DDoS category.

| Label | Meaning                           |
| ----- | --------------------------------- |
| 1     | DoS or DDoS                       |
| 0     | Benign or another attack category |

The negative class is intentionally named **Non-DoS/DDoS**, rather than simply Benign, because it also contains Probe, Web Attacks, and BruteForce records.

### 2. Multiclass Classification

The multiclass task groups the original six categories into four classes.

| Class        | Original categories            |
| ------------ | ------------------------------ |
| Benign       | Benign                         |
| DoS          | DoS                            |
| DDoS         | DDoS                           |
| Other Attack | Probe, Web Attacks, BruteForce |

This formulation allows the models to distinguish DoS and DDoS attacks while retaining information about other malicious traffic.

## Features and Preprocessing

### Selected features

Fifteen numerical features are used for model training.

| Feature  | Description                             |
| -------- | --------------------------------------- |
| dlBytes  | Downlink bytes                          |
| dlMcs    | Downlink modulation and coding scheme   |
| dlBler   | Downlink block error rate               |
| ulBytes  | Uplink bytes                            |
| ulMcs    | Uplink modulation and coding scheme     |
| ulBler   | Uplink block error rate                 |
| phr      | Power headroom report                   |
| pcmax    | Maximum UE transmit power               |
| rsrq     | Reference signal received quality       |
| sinr     | Signal-to-interference-plus-noise ratio |
| rsrp     | Reference signal received power         |
| rssi     | Received signal strength indicator      |
| cqi      | Channel quality indicator               |
| pucchSnr | PUCCH signal-to-noise ratio             |
| puschSnr | PUSCH signal-to-noise ratio             |

### Excluded columns

The following columns are excluded from model features:

- `ue_id`: Identifier rather than a direct measurement feature.
- `rnti`: Identifier with missing values.
- `timestamp`: Used as a grouping variable, not as a predictive feature.
- `ri`, `cellid`, `in_sync`, `pmi`: Constant columns in the analyzed dataset.
- `traffic_type`: Excluded to avoid potential target leakage.
- `attack_category`: Original target label.
- `attack_subcategory`: Original detailed target label.

The dataset audit identified missing values only in `rnti`. Since this column is not used as a model feature, these missing values do not require imputation for the selected feature set.

### Preprocessing workflow

The preprocessing pipeline includes:

1. Loading the SQLite dataset.
2. Validating the expected table and columns.
3. Auditing missing values, duplicate rows, and unique values.
4. Mapping original attack categories to the binary and multiclass targets.
5. Selecting the 15 numerical features.
6. Sorting and grouping records using timestamps where required.
7. Splitting data while preserving timestamp groups.
8. Validating the resulting train/test partitions.

## Machine Learning Models

Three supervised learning algorithms are implemented.

### Decision Tree

A tree-based classifier that learns decision rules from the input features.

### Random Forest

An ensemble learning algorithm that combines multiple decision trees. Random Forest is used as the primary model in the main experimental comparisons.

### Logistic Regression

A linear classification model used as a baseline for comparison. StandardScaler is included in its preprocessing pipeline.

### Evaluation metrics

The following metrics are used:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score

Macro-averaged metrics are particularly important because they give equal importance to each class, regardless of its support.

## Project Architecture

The source code is organized into modular components to separate data processing, model evaluation, analysis, visualization, and experiment execution.

```text
wireless-dos-ddos-detection/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── results/
│   └── figures/
│
├── src/
│   ├── config/
│   │   └── settings.py
│   │
│   ├── data/
│   │   ├── alignment.py
│   │   ├── audit.py
│   │   ├── database.py
│   │   ├── loader.py
│   │   ├── preprocessing.py
│   │   ├── splitter.py
│   │   └── validation.py
│   │
│   ├── models/
│   │   └── model_factory.py
│   │
│   ├── evaluation/
│   │   ├── ablation.py
│   │   ├── cross_validation.py
│   │   ├── feature_importance.py
│   │   └── metrics.py
│   │
│   ├── analysis/
│   │   ├── ablation.py
│   │   ├── dos_errors.py
│   │   ├── labels.py
│   │   ├── sessions.py
│   │   ├── slowloris.py
│   │   ├── statistical_tests.py
│   │   ├── timestamp_groups.py
│   │   └── traffic_features.py
│   │
│   ├── visualization/
│   │   ├── confusion_matrix.py
│   │   ├── feature_distributions.py
│   │   ├── feature_importance.py
│   │   └── traffic_features.py
│   │
│   └── experiments/
│       ├── analyze_dos_errors.py
│       ├── analyze_labels.py
│       ├── analyze_sessions.py
│       ├── analyze_slowloris_similarity.py
│       ├── analyze_timestamp_groups.py
│       ├── analyze_traffic_features.py
│       ├── cross_validate.py
│       ├── cross_validation_detailed.py
│       ├── data_audit.py
│       ├── feature_ablation.py
│       ├── feature_importance.py
│       ├── feature_subset.py
│       ├── prepare_data.py
│       ├── slowloris_feature_ablation.py
│       ├── slowloris_fold_comparison.py
│       ├── split_data.py
│       ├── test_slowloris_differences.py
│       └── train_models.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Module responsibilities

| Module          | Responsibility                                                                 |
| --------------- | ------------------------------------------------------------------------------ |
| `config`        | Centralized paths, feature definitions, labels, and experiment settings        |
| `data`          | Dataset loading, auditing, preprocessing, alignment, splitting, and validation |
| `models`        | Model construction and configuration                                           |
| `evaluation`    | Metrics, cross-validation, feature importance, and ablation evaluation         |
| `analysis`      | Dataset analysis, statistical tests, session analysis, and error investigation |
| `visualization` | Generation and saving of experimental plots                                    |
| `experiments`   | Executable entry points for individual experiments                             |

The modular architecture reduces code duplication and makes it easier to maintain, test, and extend the experimental pipeline.

## Requirements

- Python 3.14.7 was used during development.
- pip
- Git

The required Python packages are listed in `requirements.txt`.

Main dependencies:

- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Joblib
- Jupyter
- IPykernel
- Streamlit

## Installation

Clone the repository:

```bash
git clone <REPOSITORY_URL>
cd wireless-dos-ddos-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

The raw dataset is not included in this repository.

Download the Lower Layer dataset from the official dataset source and place the SQLite database in:

```text
dataset/raw/Lower_Layer_Data.db
```

The expected database structure is:

```text
Database: Lower_Layer_Data.db
Table: lower_layer_data
```

Make sure the database and table names match the paths and settings defined in:

```text
src/config/settings.py
```

The `dataset/raw/` and `dataset/processed/` directories are excluded from Git to avoid committing large dataset files.

## Running the Experiments

Run commands from the repository root directory with the virtual environment activated.

All experiments are executed as Python modules using the `-m` option.

### 1. Dataset audit

```bash
python -m src.experiments.data_audit
```

Checks dataset dimensions, missing values, duplicates, unique values, and other data quality properties.

### 2. Dataset preparation

```bash
python -m src.experiments.prepare_data
```

Loads the raw dataset and prepares the processed data for subsequent experiments.

### 3. Dataset splitting

```bash
python -m src.experiments.split_data
```

Creates grouped train/test partitions and validates that timestamp groups do not overlap.

### 4. Model training

```bash
python -m src.experiments.train_models
```

Trains and evaluates Decision Tree, Random Forest, and Logistic Regression models for binary and multiclass classification.

### 5. Cross-validation

```bash
python -m src.experiments.cross_validate
```

Evaluates model performance using five-fold Stratified Group K-Fold cross-validation.

### 6. Detailed cross-validation

```bash
python -m src.experiments.cross_validation_detailed
```

Generates detailed predictions, classification reports, and confusion matrices.

### 7. Feature importance

```bash
python -m src.experiments.feature_importance
```

Calculates permutation feature importance using Macro F1 as the scoring metric.

### 8. Feature ablation

```bash
python -m src.experiments.feature_ablation
```

Investigates the impact of removing downlink and uplink byte counters from the full feature set.

### 9. Feature subset evaluation

```bash
python -m src.experiments.feature_subset
```

Evaluates models using only the two byte-counter features.

### 10. Additional analyses

The following commands run supplementary investigations:

```bash
python -m src.experiments.analyze_labels
python -m src.experiments.analyze_sessions
python -m src.experiments.analyze_timestamp_groups
python -m src.experiments.analyze_traffic_features
python -m src.experiments.analyze_dos_errors
```

Slowloris-specific investigations:

```bash
python -m src.experiments.analyze_slowloris_similarity
python -m src.experiments.test_slowloris_differences
python -m src.experiments.slowloris_feature_ablation
python -m src.experiments.slowloris_fold_comparison
```

**Execution order:** For a fresh environment, first audit and prepare the dataset, then create the split and run the training and evaluation experiments. Supplementary analyses can be executed independently when their required inputs are available.

## Experimental Results

The following results were obtained during the experiments.

### Five-fold Cross-Validation

Random Forest was evaluated using two feature configurations:

- All 15 selected features.
- Byte-counter features only (`dlBytes`, `ulBytes`).

#### Binary Classification

| Metric          | All 15 Features | Byte Features Only |
| --------------- | --------------: | -----------------: |
| Accuracy        | 0.9908 ± 0.0011 |    0.9894 ± 0.0013 |
| Macro Precision | 0.9900 ± 0.0012 |    0.9894 ± 0.0014 |
| Macro Recall    | 0.9915 ± 0.0009 |    0.9891 ± 0.0012 |
| Macro F1-score  | 0.9907 ± 0.0011 |    0.9892 ± 0.0013 |

#### Multiclass Classification

| Metric          | All 15 Features | Byte Features Only |
| --------------- | --------------: | -----------------: |
| Accuracy        | 0.9852 ± 0.0009 |    0.9811 ± 0.0008 |
| Macro Precision | 0.9874 ± 0.0009 |    0.9791 ± 0.0013 |
| Macro Recall    | 0.9773 ± 0.0013 |    0.9765 ± 0.0016 |
| Macro F1-score  | 0.9821 ± 0.0010 |    0.9778 ± 0.0012 |

The reported values are mean ± standard deviation across five folds.

### Main observations

- Binary classification achieved a higher Macro F1-score than multiclass classification.
- The full 15-feature configuration produced the strongest overall results.
- Byte-counter features alone retained substantial predictive information.
- The multiclass model achieved high overall performance, although DoS recall was lower than the other classes.
- The difference between the two feature configurations suggests that radio-layer measurements provide additional information beyond traffic volume alone.

## Feature Importance and Ablation

### Permutation Feature Importance

Permutation importance measures the reduction in model performance after randomly permuting a feature.

The analysis identifies `dlBytes` and `ulBytes` as the most influential features in both classification tasks.

For multiclass classification, the most influential features were:

1. `dlBytes`
2. `ulBytes`
3. `rsrp`
4. `phr`
5. `sinr`

For binary classification, the most influential features were:

1. `dlBytes`
2. `ulBytes`
3. `dlBler`
4. `phr`
5. `rsrp`

Permutation importance indicates predictive contribution within the evaluated model. It does not establish a causal relationship between a feature and an attack.

### Feature Ablation

Removing both byte-counter features reduced performance:

| Task       | Full Model Macro F1 | Without Byte Features | Difference |
| ---------- | ------------------: | --------------------: | ---------: |
| Multiclass |              0.9805 |                0.8411 |    -0.1394 |
| Binary     |              0.9897 |                0.9085 |    -0.0812 |

This experiment confirms that byte-counter features contribute substantially to the predictive performance of the evaluated models.

However, the byte-only experiment also achieved strong results, showing that these two features contain considerable information about the traffic categories.

## Additional Analysis

### DoS Classification Errors

The detailed error analysis investigated which DoS subcategories were most difficult to classify.

| DoS Subcategory | Samples | Correctly Classified | Recall |
| --------------- | ------: | -------------------: | -----: |
| Slowloris       |   1,104 |                  921 | 0.8342 |
| ACK             |     648 |                  599 | 0.9244 |
| ICMP            |   1,037 |                1,000 | 0.9643 |
| SYN             |     892 |                  877 | 0.9832 |
| UDP             |   1,040 |                1,040 | 1.0000 |

Slowloris was the most challenging DoS subcategory.

Most misclassified Slowloris samples were predicted as DDoS, suggesting that the selected features may not sufficiently distinguish these traffic patterns in the evaluated dataset.

### Slowloris Investigation

Additional experiments compared correctly classified and misclassified Slowloris samples.

The investigation included:

- Feature distribution comparisons.
- Statistical significance testing.
- Mann–Whitney U tests.
- Multiple-comparison adjustment.
- Cliff's delta effect-size analysis.
- Feature ablation.
- Fold-level performance comparison.

Removing `dlMcs` slightly improved the overall Slowloris recall in the evaluated holdout comparison. However, the improvement was not consistent across all cross-validation folds.

For this reason, the original 15-feature configuration remains the primary model configuration rather than replacing it with a reduced feature set based on one experiment.

### Temporal and Session Analysis

Timestamp analysis revealed that attack categories were collected in distinct temporal periods.

This is important because randomly splitting individual records can create overly optimistic results when temporally related records appear in both training and testing sets.

To reduce this risk, timestamp groups are kept together during data splitting and cross-validation.

## Results and Outputs

Experimental outputs are saved under:

```text
results/
├── confusion_matrix_binary_all_15_features.csv
├── confusion_matrix_binary_byte_features_only.csv
├── confusion_matrix_multiclass_all_15_features.csv
├── confusion_matrix_multiclass_byte_features_only.csv
├── cross_validation_results.csv
├── cross_validation_summary.csv
├── cv_classification_report.csv
├── dos_error_breakdown.csv
├── dos_feature_comparison.csv
├── dos_subcategory_performance.csv
├── feature_ablation_results.csv
├── model_metrics.csv
│
├── slowloris_comparison_statistics.csv
├── slowloris_feature_ablation_results.csv
├── slowloris_fold_differences.csv
├── slowloris_fold_results.csv
├── slowloris_fold_summary.csv
└── slowloris_statistical_tests.csv
```

Visualizations are saved in:

```text
results/figures/
```

These include:

- Binary feature importance.
- Multiclass feature importance.
- Downlink and uplink byte distributions.
- Slowloris feature comparisons.

Some additional prediction and sample-level analysis files may be generated during experiments. Large intermediate files are intentionally not required to reproduce the main reported metrics.

## Methodology and Limitations

The experimental results should be interpreted in the context of the dataset and evaluation methodology.

### 1. Timestamp Grouping

The dataset contains multiple records associated with the same timestamp.

Stratified Group K-Fold is used to ensure that records sharing a timestamp are assigned to the same fold.

The implementation uses:

- Five folds.
- Shuffling enabled.
- Random state 42.
- Timestamp as the grouping variable.

This prevents timestamp-group overlap between training and testing partitions.

### 2. Temporal Generalization

The dataset contains attack categories collected during distinct temporal sessions.

Although timestamp grouping prevents records with identical timestamps from appearing in different partitions, it does not guarantee that entire attack sessions or collection periods are isolated.

Therefore, the reported results should not be interpreted as proof of generalization to completely unseen attack sessions or future collection periods.

A dedicated session-level or chronological evaluation would be necessary to establish that stronger form of generalization.

### 3. Dataset Scope

The experiments use a 5G Open RAN lower-layer dataset.

The results cannot automatically be generalized to other wireless technologies, deployment environments, devices, or network configurations.

### 4. Feature Importance

Permutation importance and ablation experiments describe the behavior of the trained models on the evaluated data.

They do not prove that a particular feature causes or directly represents a specific attack.

### 5. Model Performance

High classification scores on this dataset do not necessarily imply equivalent performance in real-world production networks.

Further testing on independent datasets and real network deployments would be needed before practical deployment.

## Reproducibility

To improve reproducibility:

- A fixed random state of `42` is used in the main splitting and evaluation configuration.
- The number of cross-validation folds is set to `5`.
- Dataset paths and feature definitions are centralized in `src/config/settings.py`.
- Dependencies are documented in `requirements.txt`.
- Experiments are organized as executable Python modules.
- Evaluation metrics and generated outputs are saved for inspection.

The raw dataset is not included in the repository and must be obtained separately from the original source.

## Future Improvements

Potential extensions include:

- Evaluation on additional independent wireless network datasets.
- Session-level and chronological train/test evaluation.
- Hyperparameter optimization.
- Additional ensemble and boosting algorithms.
- Feature selection and dimensionality reduction.
- More detailed analysis of attack behavior across different UEs.
- Evaluation of computational cost and inference latency.
- Deployment of the trained model in a network monitoring environment.

## References

1. NetsLab, _NetsLab-5GORAN-IDD Dataset_.  
   https://netslab.ucd-cs.ie/netslab-datasets/netslab-5goran-idd/

2. Zenodo, _NetsLab-5GORAN-IDD Dataset Repository_.  
   https://zenodo.org/records/18923275

3. Scikit-learn Documentation, _Machine Learning in Python_.  
   https://scikit-learn.org/stable/

4. Scikit-learn Documentation, _StratifiedGroupKFold_.  
   https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html

---

## License

No license has been specified for this project. The dataset remains subject to its original source's terms and conditions.
