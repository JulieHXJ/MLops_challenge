"""Configuration file for the challenge, containing constants.

and settings used across the codebase.
"""

RANGE_COLUMNS = ["f008", "f054"]
SEQUENCE_COLUMNS = ["f017", "f090"]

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


REGISTERED_MODEL_PREFIX = "MaterialChampion"

# RMSE is lower-better. Register only if rmse <= this threshold.
MAX_RMSE_TO_REGISTER = 100.0

"""Experiment configuration.

To run a new experiment:
  1. Add or pick a FEATURE_SET
  2. Add or pick MODEL_PARAMS
  3. Edit ACTIVE_EXPERIMENTS at the bottom — that's the only thing you need to change
"""

# ==================================================
# Constants
# ==================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2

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

# ==================================================
# Feature sets
# — Add new sets here; reference them in ACTIVE_EXPERIMENTS
# ==================================================

class FeatureGroups:
    NUMERIC_BASE = [
        "f002", "f007", "f016", "f019",
        "f024", "f026", "f029", "f033", "f047",
        "f049", "f062", "f063", "f067", "f071",
        "f073", "f074", "f078", "f093",
    ]
    RANGE_SPLIT = [
        "f008_low", "f008_high",
        "f054_low", "f054_high",
    ]
    F017_CURVE = [
        "f017_mean_y", "f017_std_y", "f017_max_y",
        "f017_min_y", "f017_auc", "f017_slope", "f017_peak_x",
    ]
    F090_CURVE = [
        "f090_mean_y", "f090_std_y", "f090_max_y",
        "f090_min_y", "f090_auc", "f090_slope", "f090_knee_location",
    ]
    HAND_PICKED = [
        "f017_peak_x", "f017_slope",
        "f071",
        "f090_transition_start_temp",
        "f054_low",
        "f029",
        "f008_low",
        "f090_knee_location",
        "f019",
        "f073",
        "f090_transition_end_temp",
        "f024",
        "f008_high",
        "f033",
        "f017_std_y",
        "f012",
        "f047",
        "f093",
        "f067",
        "f017_min_y"
    ]
    CURVE_ALL = F017_CURVE + F090_CURVE
    BASELINE = [
        "f029", "f073"
    ]


FEATURE_SETS: dict[str, list[str]] = {
    "numeric_baseline": (
        FeatureGroups.NUMERIC_BASE
        + FeatureGroups.RANGE_SPLIT
    ),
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
    "graph_only": FeatureGroups.CURVE_ALL,
    # "hand_picked_linear": [
    #     "f016", "f019", "f026", "f029", "f033",
    #     "f049", "f062", "f071", "f073", "f074",
    #     "f008_low", "f008_high", "f054_low", "f054_high",
    #     "f017_mean_y", "f017_max_y", "f017_min_y", "f017_auc",
    # ],
    # f021 / f085 are large-scale targets — try adding
    # ratio and interaction features that might capture
    # the variance driving those large magnitudes
    "numeric_plus_ratios": (
        FeatureGroups.NUMERIC_BASE
        + FeatureGroups.RANGE_SPLIT
        + FeatureGroups.CURVE_ALL
        + [
            # These are engineered in your feature pipeline already?
            # If not, add them there and reference here
            "f016_f019_ratio",   # placeholder — replace with real ratio cols
            "f026_f029_ratio",
        ]
    ),
    "hand_picked": FeatureGroups.HAND_PICKED,
    "baseline": FeatureGroups.BASELINE
}

# ==================================================
# Model parameter library
# ==================================================

MODEL_PARAMS: dict[str, dict] = {
    "linear_regression": {},

    "ridge": {
        "alpha": 1.0,
        "random_state": RANDOM_STATE,
    },
    # Stronger regularisation — useful if f021/f085 are
    # being driven by a few outlier rows
    "ridge_strong": {
        "alpha": 10.0,
        "random_state": RANDOM_STATE,
    },

    "elastic_net": {
        "alpha": 0.1,
        "l1_ratio": 0.5,
        "max_iter": 2000,
        "random_state": RANDOM_STATE,
    },
    # More L1 pressure → implicit feature selection,
    # helps when only a few features drive large targets
    "elastic_net_sparse": {
        "alpha": 0.5,
        "l1_ratio": 0.8,
        "max_iter": 2000,
        "random_state": RANDOM_STATE,
    },

    "extra_trees": {
        "n_estimators": 1000,
        "max_depth": 3,
        "min_samples_leaf": 3,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },

    "random_forest": {
        "n_estimators": 2000,
        "max_depth": 3,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    # Deeper trees — f021/f085 may need more complex splits
    # to capture their variance
    "random_forest_deep": {
        "n_estimators": 2000,
        "max_depth": 5,
        "min_samples_leaf": 2,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },

    "xgboost": {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    # Deeper + more regularised — targets with high RMSE
    # often need deeper trees but also reg_lambda to prevent
    # the model latching onto the few large-value rows
    "xgboost_deep": {
        "n_estimators": 1000,
        "learning_rate": 0.03,   # slower learning → less overfit on outlier rows
        "max_depth": 6,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "reg_lambda": 5.0,       # L2 — dampens large predictions
        "reg_alpha": 0.5,        # L1 — sparsity on large targets
        "objective": "reg:squarederror",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },

    "catboost": {
        "iterations": 2000,
        "learning_rate": 0.05,
        "depth": 4,
        "loss_function": "MultiRMSE",
        "eval_metric": "MultiRMSE",
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "allow_writing_files": False,
    },
    # Shallower + more iterations → better generalisation
    # on small dataset (318 rows). l2_leaf_reg dampens
    # predictions on the large-magnitude targets
    "catboost_regularised": {
        "iterations": 2000,
        "learning_rate": 0.03,
        "depth": 3,              # shallower → less overfit on 318 rows
        "l2_leaf_reg": 5.0,      # L2 on leaf values — key for large-scale targets
        "loss_function": "MultiRMSE",
        "eval_metric": "MultiRMSE",
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "allow_writing_files": False,
    },
    # Wider + bagging — diversity helps when targets
    # have very different magnitudes
    "catboost_bagging": {
        "iterations": 2000,
        "learning_rate": 0.005,
        "depth": 3,
        "l2_leaf_reg": 3.0,
        "bagging_temperature": 0.7,  # Bayesian bootstrap — good for small datasets
        "loss_function": "MultiRMSE",
        "eval_metric": "MultiRMSE",
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "allow_writing_files": False,
    },



    

}


# ==================================================
# Transformation presets
# ==================================================

def standard_scaling(feature_set: str) -> dict:
    """Scale all features with StandardScaler."""
    return {"standard": FEATURE_SETS[feature_set], "minmax": []}


def no_scaling() -> dict:
    """Tree-based models don't need scaling."""
    return {"standard": [], "minmax": []}


# ==================================================
# Active experiments
# — Edit only this to control what runs
#
# Priority this round:
#   1. Attack f021 and f085 (18M / 33M RMSE) with deeper trees + regularisation
#   2. Try catboost_regularised and catboost_bagging on all_engineered
#   3. Try xgboost_deep on all_engineered
#   4. Keep current champions running so they can defend
# ==================================================

ACTIVE_EXPERIMENTS: dict[str, dict] = {

    # ── Current champions — keep running so they can defend ────────────
    "xgb_numeric_baseline": {
        "model": "xgboost",
        "feature_set": "numeric_baseline",
        "transform": no_scaling(),
    },
    "ridge_numeric_plus_f090": {
        "model": "ridge",
        "feature_set": "numeric_plus_f090",
        "transform": standard_scaling("numeric_plus_f090"),
    },
    "catboost_numeric_plus_f017": {
        "model": "catboost",
        "feature_set": "numeric_plus_f017",
        "transform": no_scaling(),
    },
    "catboost_numeric_plus_f090": {
        "model": "catboost",
        "feature_set": "numeric_plus_f090",
        "transform": no_scaling(),
    },
    "linear_regression_numeric_plus_f090": {
        "model": "linear_regression",
        "feature_set": "numeric_plus_f090",
        "transform": standard_scaling("numeric_plus_f090"),
    },

    # ── Round 2: attack f021 and f085 ──────────────────────────────────
    # Both are large-magnitude targets — likely need deeper trees
    # with explicit regularisation to stop the model over-predicting
    "catboost_regularised_all_engineered": {
        "model": "catboost_regularised",
        "feature_set": "all_engineered",
        "transform": no_scaling(),
    },
    "catboost_bagging_all_engineered": {
        "model": "catboost_bagging",
        "feature_set": "all_engineered",
        "transform": no_scaling(),
    },
    "xgboost_deep_all_engineered": {
        "model": "xgboost_deep",
        "feature_set": "all_engineered",
        "transform": no_scaling(),
    },
    "random_forest_deep_all_engineered": {
        "model": "random_forest_deep",
        "feature_set": "all_engineered",
        "transform": no_scaling(),
    },
    # ── Round 2: linear with stronger regularisation ────────────────────
    # f021/f085 might be partially linear — ridge_strong
    # pushes harder to avoid fitting the large-value noise
    "ridge_strong_all_engineered": {
        "model": "ridge_strong",
        "feature_set": "all_engineered",
        "transform": standard_scaling("all_engineered"),
    },
    "elastic_net_sparse_all_engineered": {
        "model": "elastic_net_sparse",
        "feature_set": "all_engineered",
        "transform": standard_scaling("all_engineered"),
    },
    "linear_regression_hand_picked": {
        "model": "linear_regression",
        "feature_set": "hand_picked",
        "transform": standard_scaling("hand_picked"),
    },
    "linear_regression_baseline":{
        "model": "linear_regression",
        "feature_set": "baseline",
        "transform": no_scaling(),
    },
    "linear_regression_standarised_baseline":{
        "model": "linear_regression",
        "feature_set": "baseline",
        "transform": standard_scaling("baseline"),
    },
    "trial-1":{
        "model": "linear_regression",
        "feature_set": "hand_picked",
        "transform": standard_scaling("hand_picked"),
    }
}


# ==================================================
# Experiment builder — don't edit
# ==================================================

def build_experiment(active: dict[str, dict]) -> dict[str, dict]:
    built = {}
    for exp_name, spec in active.items():
        model_key = spec["model"]
        feature_set_key = spec["feature_set"]

        if model_key not in MODEL_PARAMS:
            raise ValueError(
                f"[{exp_name}] Unknown model '{model_key}'. "
                f"Available: {list(MODEL_PARAMS.keys())}"
            )
        if feature_set_key not in FEATURE_SETS:
            raise ValueError(
                f"[{exp_name}] Unknown feature set '{feature_set_key}'. "
                f"Available: {list(FEATURE_SETS.keys())}"
            )

        built[exp_name] = {
            "model":          model_key,
            "feature_set":    feature_set_key,
            "features":       list(FEATURE_SETS[feature_set_key]),
            "targets":        list(TARGETS),
            "params":         dict(MODEL_PARAMS[model_key]),
            "transformation": spec["transform"],
        }
    return built


experiment = build_experiment(ACTIVE_EXPERIMENTS)
