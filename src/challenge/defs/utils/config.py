"""Configuration file for the challenge, containing constants.

and settings used across the codebase.
"""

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
