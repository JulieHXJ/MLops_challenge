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

FEATURES = ["f002", "f007", "f011", "f012"]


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
    },
    "xgboost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    },
    "linear_regression": {},
}
