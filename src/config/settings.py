from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset paths
RAW_DATASET_PATH = (
    PROJECT_ROOT / "dataset" / "raw" / "Lower_Layer_Data.db"
)

PROCESSED_DATASET_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "ml_dataset.csv"
)

PROCESSED_DATASET_DIR = PROCESSED_DATASET_PATH.parent

# SQLite configuration
DATABASE_TABLE = "lower_layer_data"

# Model features
FEATURES = [
    "dlBytes",
    "dlMcs",
    "dlBler",
    "ulBytes",
    "ulMcs",
    "ulBler",
    "phr",
    "pcmax",
    "rsrq",
    "sinr",
    "rsrp",
    "rssi",
    "cqi",
    "pucchSnr",
    "puschSnr",
]

# Dataset metadata
METADATA_COLUMNS = [
    "timestamp",
    "attack_category",
]

# Target columns
MULTICLASS_TARGET = "target_multiclass"
BINARY_TARGET = "target_binary"

TARGET_COLUMNS = [
    MULTICLASS_TARGET,
    BINARY_TARGET,
]

# Binary target configuration
DOS_DDOS_CATEGORIES = ["DoS", "DDoS"]

# Cross-validation and splitting configuration
RANDOM_STATE = 42
N_SPLITS = 5


# Model and result directories
MODEL_DIR = PROJECT_ROOT / "models"

RESULT_DIR = PROJECT_ROOT / "results"

FIGURE_DIR = RESULT_DIR / "figures"


# Experiment configurations
EXPERIMENTS = {
    "multiclass": {
        "target": MULTICLASS_TARGET,
        "classes": [
            "Benign",
            "DoS",
            "DDoS",
            "Other Attack",
        ],
        "display_labels": [
            "Benign",
            "DoS",
            "DDoS",
            "Other Attack",
        ],
    },
    "binary": {
        "target": BINARY_TARGET,
        "classes": [0, 1],
        "display_labels": [
            "Non-DoS/DDoS",
            "DoS/DDoS",
        ],
    },
}


# Cross-validation feature configurations

BYTE_FEATURES = [
    "dlBytes",
    "ulBytes",
]

FEATURE_SETS = {
    "all_15_features": FEATURES,
    "byte_features_only": BYTE_FEATURES,
}

TASKS = {
    "multiclass": MULTICLASS_TARGET,
    "binary": BINARY_TARGET,
}