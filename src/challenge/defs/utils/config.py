"""Configuration file for the challenge, containing constants.

and settings used across the codebase.
"""

DELETED_COLS = ["mandatory_filter", "f023", "f041", "f052", "f088", "f005"]

TARGETS = [
    "f004",
    "f009",
    "f021",
    "f031",
    "f038",
    "f044",
    "f056",
    "f068",
    "f081",
    "f085",
]

FEATURES = [
    "f002",
    "f007",
    "f011",
    "f012",
    "f016",
    "f019",
    "f024",
    "f026",
    "f029",
    "f033",
    "f036",
    "f047",
    "f049",
    "f062",
    "f063",
    "f067",
    "f071",
    "f073",
    "f074",
    "f078",
    "f093",
    "f008_low",
    "f008_high",
    "f054_low",
    "f054_high",
    "f017_mean_y",
    "f017_std_y",
    "f017_max_y",
    "f017_min_y",
    "f017_auc",
    "f017_slope",
    "f017_peak_x",
    "f090_mean_y",
    "f090_std_y",
    "f090_max_y",
    "f090_min_y",
    "f090_auc",
    "f090_slope",
    "f090_knee_location",
]


MANDATORY_FILTERS = {
    "f023": 0,
    "f041": 0,
}


SEQUENCE_PAIR_COUNT_FILTERS = {
    "f090": {
        "min_pairs": 5,
        "operator": ">",
        "separator": ";",
    }
}


QUALITY_FLAG_FILTERS = {
    "f012": 1,
}

SEQUENCE_COLUMNS = ["f017", "f090"]

RANDOM_STATE = 42
TEST_SIZE = 0.2

RANGE_COLUMNS = ["f008", "f054"]


params: dict = {
    "random_forest": {
        "n_estimators": 200,
        "max_depth": None,
        "random_state": 42,
        "n_jobs": -1,
        "scaler_name": "standard",  # You can change this to "minmax" or None
    },
    "xgboost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "scaler_name": "standard",
    },
    "linear_regression": {
        "scaler_name": "standard",
    },
}

experiment = {
    "multiout_xgboost": {
        "params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        },
        "features": ["f002", "f007", "f011", "f012", "f016", "f019", "f024", "f026", "f029", "f033", "f036", "f047", "f049", "f062", "f063", "f067", "f071", "f073", "f074", "f078", "f093", "f008_low", "f008_high", "f054_low", "f054_high", "f017_mean_y", "f017_std_y", "f017_max_y", "f017_min_y", "f017_auc", "f017_slope", "f017_peak_x", "f090_mean_y", "f090_std_y", "f090_max_y", "f090_min_y", "f090_auc", "f090_slope", "f090_knee_location"],
        "targets": TARGETS,
        "transformation":{
            "standard": ["f002", "f007", "f011", "f012", "f016", "f019", "f024", "f026", "f029", "f033", "f036", "f047", "f049", "f062", "f063", "f067", "f071", "f073", "f074", "f078", "f093", "f008_low", "f008_high", "f054_low", "f054_high", "f017_mean_y", "f017_std_y", "f017_max_y", "f017_min_y", "f017_auc", "f017_slope", "f017_peak_x", "f090_mean_y", "f090_std_y", "f090_max_y", "f090_min_y", "f090_auc", "f090_slope", "f090_knee_location"],
            "minmax": []
        }
    },
    "multiout_random_forest": {
        "params": {
            "n_estimators": 200,
            "max_depth": None,
            "random_state": 42,
            "n_jobs": -1,
        },
        "features": ["f002", "f007", "f011", "f012", "f016", "f019", "f024", "f026", "f029", "f033", "f036", "f047", "f049", "f062", "f063", "f067", "f071", "f073", "f074", "f078", "f093", "f008_low", "f008_high", "f054_low", "f054_high", "f017_mean_y", "f017_std_y", "f017_max_y", "f017_min_y", "f017_auc", "f017_slope", "f017_peak_x", "f090_mean_y", "f090_std_y", "f090_max_y", "f090_min_y", "f090_auc", "f090_slope", "f090_knee_location"],
        "targets": TARGETS,
        "transformation":{
            "standard": ["f002", "f007", "f011", "f012", "f016", "f019", "f024", "f026", "f029", "f033", "f036", "f047", "f049", "f062", "f063", "f067", "f071", "f073", "f074", "f078", "f093", "f008_low", "f008_high", "f054_low", "f054_high", "f017_mean_y", "f017_std_y", "f017_max_y", "f017_min_y", "f017_auc", "f017_slope", "f017_peak_x", "f090_mean_y", "f090_std_y", "f090_max_y", "f090_min_y", "f090_auc", "f090_slope", "f090_knee_location"],
            "minmax": []
        }
    }
}

import dagster as dg

experiment_partitions = dg.StaticPartitionsDefinition(list(experiment.keys()))
