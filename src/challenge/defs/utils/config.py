"""Configuration file for the challenge, containing constants.

and settings used across the codebase.
"""

from copy import deepcopy
# ==================================================
# Columns
# ==================================================

RANGE_COLUMNS = ["f008", "f054"]
SEQUENCE_COLUMNS = ["f017", "f090"]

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

NON_FEATURE_COLUMNS = [
        "source_file",
        "flag_f012",
        "f017",
        "f090",
    ]

DROP_COLUMNS_ALWAYS = [
        "f052",
        "f088",
        "f005",
    ]

DROP_COLUMNS_AFTER_FILTER = [
        "f014",
        "f059",
    ]


# ==================================================
# Filtering
# ==================================================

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

F017_Y_MAX_THRESHOLD = 1.0


# ==================================================
# Feature groups
# ==================================================
class FeatureGroups:
    NUMERIC_BASE = [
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
    ]

    RANGE_SPLIT = [
        "f008_low",
        "f008_high",
        "f054_low",
        "f054_high",
    ]

    F017_CURVE = [
        "f017_mean_y",
        "f017_std_y",
        "f017_max_y",
        "f017_min_y",
        "f017_auc",
        "f017_slope",
        "f017_peak_x",
    ]

    F090_CURVE = [
        "f090_mean_y",
        "f090_std_y",
        "f090_max_y",
        "f090_min_y",
        "f090_auc",
        "f090_slope",
        "f090_knee_location",
    ]

    CURVE_ALL = F017_CURVE + F090_CURVE



FEATURE_SETS = {
    "numeric_baseline": (
        FeatureGroups.NUMERIC_BASE
        + FeatureGroups.RANGE_SPLIT
    ),
    "graph_only": FeatureGroups.CURVE_ALL,
    "numeric_plus_f017": (
        FeatureGroups.NUMERIC_BASE
        + FeatureGroups.RANGE_SPLIT
        + FeatureGroups.F017_CURVE
    ),
    "numeric_plus_f090": (
        FeatureGroups.NUMERIC_BASE
        + FeatureGroups.RANGE_SPLIT
        + FeatureGroups.F090_CURVE
    ),
    "all_engineered": (
        FeatureGroups.NUMERIC_BASE
        + FeatureGroups.RANGE_SPLIT
        + FeatureGroups.CURVE_ALL
    ),
}


# def get_feature_set(feature_set_name: str) -> list[str]:
#     """Return a copy of a named feature set."""

#     if feature_set_name not in FeatureSets.BY_NAME:
#         raise ValueError(
#             f"Unknown feature set: {feature_set_name}. "
#             f"Available feature sets: {list FeatureSets.BY_NAME.keys()}"
#         )

#     return list(FeatureSets.BY_NAME[feature_set_name])


# ==================================================
# Training
# ==================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ==================================================
# Model registry
# ==================================================
REGISTERED_MODEL_PREFIX = "InjectionMolding"

# RMSE is lower-better. Register only if rmse <= this threshold.
MAX_RMSE_TO_REGISTER = 100.0

# ==================================================
# Model parameters
# ==================================================

MODEL_PARAMS = {
    "ridge": {
        "alpha": 1.0,
        "random_state": RANDOM_STATE,
        "scaler_name": "standard",
        "multioutput_wrapper": False,
    },
    "elastic_net": {
        "alpha": 0.1,
        "l1_ratio": 0.5,
        "max_iter": 10000,
        "random_state": RANDOM_STATE,
        "scaler_name": "standard",
        "multioutput_wrapper": False,
    },
    "extra_trees": {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 2,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "scaler_name": None,
        "multioutput_wrapper": False,
    },
    "xgboost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "scaler_name": None,
        "multioutput_wrapper": True,
    },
    "catboost": {
        "iterations": 500,
        "learning_rate": 0.05,
        "depth": 6,
        "loss_function": "MultiRMSE",
        "eval_metric": "MultiRMSE",
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "allow_writing_files": False,
        "scaler_name": None,
        "multioutput_wrapper": False,
    },
}

# def get_model_params(model_name: str) -> dict:
#     """Return a copy of model parameters."""

#     if model_name not in MODEL_PARAMS:
#         raise ValueError(
#             f"Unknown model: {model_name}. "
#             f"Available models: {list(MODEL_PARAMS.keys())}"
#         )

#     return deepcopy(MODEL_PARAMS[model_name])


# params: dict = {
#     "random_forest": {
#         "n_estimators": 200,
#         "max_depth": None,
#         "random_state": 42,
#         "n_jobs": -1,
#         "scaler_name": "standard",  # You can change this to "minmax" or None
#     },
#     "xgboost": {
#         "n_estimators": 300,
#         "learning_rate": 0.05,
#         "max_depth": 6,
#         "subsample": 0.8,
#         "colsample_bytree": 0.8,
#         "random_state": 42,
#         "scaler_name": "standard",
#     },
#     "linear_regression": {
#         "scaler_name": "standard",
#     },
# }

# ==================================================
# Experiments
# ==================================================

EXPERIMENT_SPECS = {
    "ridge_all_engineered": {
        "model": "ridge",
        "feature_set": "all_engineered",
    },
    "elastic_net_all_engineered": {
        "model": "elastic_net",
        "feature_set": "all_engineered",
    },
    "extra_trees_all_engineered": {
        "model": "extra_trees",
        "feature_set": "all_engineered",
    },
    "xgb_all_engineered": {
        "model": "xgboost",
        "feature_set": "all_engineered",
    },
    "catboost_all_engineered": {
        "model": "catboost",
        "feature_set": "all_engineered",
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
        "features": [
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
        ],
        "targets": TARGETS,
        "transformation": {
            "standard": [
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
            ],
            "minmax": [],
        },
    },
    "multiout_random_forest": {
        "params": {
            "n_estimators": 200,
            "max_depth": None,
            "random_state": 42,
            "n_jobs": -1,
        },
        "features": [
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
        ],
        "targets": TARGETS,
        "transformation": {
            "standard": [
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
            ],
            "minmax": [],
        },
    },
}


experiment = {
    "xgb_numeric_baseline": {
        "model": "xgboost",
        "feature_set": "numeric_baseline",
        "features": FEATURE_SETS["numeric_baseline"],
        "targets": TARGETS,
        "params": params["xgboost"],
        "transformation": {
            "standard": FEATURE_SETS["numeric_baseline"],
            "minmax": [],
        },
    },
    "xgb_graph_only": {
        "model": "xgboost",
        "feature_set": "graph_only",
        "features": FEATURE_SETS["graph_only"],
        "targets": TARGETS,
        "params": params["xgboost"],
        "transformation": {
            "standard": FEATURE_SETS["graph_only"],
            "minmax": [],
        },
    },
    "xgb_all_engineered": {
        "model": "xgboost",
        "feature_set": "all_engineered",
        "features": FEATURE_SETS["all_engineered"],
        "targets": TARGETS,
        "params": params["xgboost"],
        "transformation": {
            "standard": FEATURE_SETS["all_engineered"],
            "minmax": [],
        },
    },
}