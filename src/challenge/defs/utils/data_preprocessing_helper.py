"""Filtering Helper."""

import pandas as pd

from challenge.defs.utils.config import TARGETS, RANGE_COLUMNS, SEQUENCE_COLUMNS
from challenge.defs.utils.curve_feature_engineering import CurveFeatureExtractor
from challenge.defs.utils.metadata_helper import metadata_extractor

DROP_COLUMNS = TARGETS + ["source_file", "flag_f012"]

# def _split_data_range(data: pd.DataFrame) -> pd.DataFrame:
#     """Split the range data in separate columns and convert to numeric."""
#     for col in RANGE_COLUMNS:
#         data[[f"{col}_low", f"{col}_high"]] = (
#             data[col].str.split("-", expand=True).astype(float)
#         )

#     data.drop(columns=RANGE_COLUMNS, inplace=True)
#     return data

def split_range_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    split ranged features f008 & f054 into low & high numeric features
    """
    data = df.copy()

    for col in RANGE_COLUMNS:
        data[[f"{col}_low", f"{col}_high"]] = (
            data[col].str.split("-", expand=True).astype(float)
        )

    data = data.drop(columns=RANGE_COLUMNS)

    return data


def filter_material_data(
    df: pd.DataFrame,
    mandatory_filters: dict,
    quality_flag_filters: dict,
    sequence_pair_count_filters: dict,
) -> tuple[pd.DataFrame, dict]:
    """Apply mandatory filters and add a configurable f012 flag.

    filter:
    - f023 == 0
    - f041 == 0
    - f090 contains more than 5 pairs

    f012 is added as a configurable flag。

    Drop columns having 35% + null values (f014, f059)
    Drop rows with null values for f017 and f067

    Drop duplicate rows!!
    """
    data = df.drop(
        columns=["f052", "f088", "f005"],
        errors="ignore",
    ).copy()

    # --------------------------------------------------
    # Mandatory filters
    # --------------------------------------------------

    cond_f023 = pd.to_numeric(
        data["f023"],
        errors="coerce",
    ).eq(mandatory_filters["f023"])

    cond_f041 = pd.to_numeric(
        data["f041"],
        errors="coerce",
    ).eq(mandatory_filters["f041"])

    f090_cfg = sequence_pair_count_filters["f090"]

    cond_f090 = (
        data["f090"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.count(f090_cfg["separator"])
        .add(1)
        .where(lambda s: s > 0, 0)
        .gt(f090_cfg["min_pairs"])
    )

    mandatory_filter = cond_f023 & cond_f041 & cond_f090

    # --------------------------------------------------
    # Quality flag
    # --------------------------------------------------

    data["flag_f012"] = pd.to_numeric(
        data["f012"],
        errors="coerce",
    ).eq(quality_flag_filters["f012"])

    # --------------------------------------------------
    # Apply filters
    # --------------------------------------------------

    filtered = (
        data.loc[mandatory_filter]
        .drop(
            columns=[
                "f023",
                "f041",
                "f014",
                "f059",
            ],
            errors="ignore",
        )
        .copy()
    )

    # --------------------------------------------------
    # Required fields
    # --------------------------------------------------

    filtered = filtered.dropna(subset=["f017", "f067"]).copy()

    # --------------------------------------------------
    # Delete duplicate
    # Ignore source_file during comparison
    # Keep first occurrence
    # --------------------------------------------------

    dup_subset = [col for col in filtered.columns if col != "source_file"]

    before_dedup = len(filtered)

    filtered = filtered.drop_duplicates(
        subset=dup_subset,
        keep="first",
    ).reset_index(drop=True)

    filtered = split_range_columns(filtered)

    duplicates_removed = before_dedup - len(filtered)

    # --------------------------------------------------
    # Metadata
    # --------------------------------------------------

    metadata = {
        **metadata_extractor(filtered),
        "f012_flag_value": quality_flag_filters["f012"],
        "f023_zero_count": int(cond_f023.sum()),
        "f041_zero_count": int(cond_f041.sum()),
        "f090_more_than_5_pairs_count": int(cond_f090.sum()),
        "passes_mandatory_filter_count": int(mandatory_filter.sum()),
        "f012_flag_count_after_filter": int(filtered["flag_f012"].sum()),
        "duplicate_rows_removed": duplicates_removed,
        "range_columns_split_and_dropped": RANGE_COLUMNS,
    }

    return filtered, metadata


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    data = split_range_columns(df)

    extractor = CurveFeatureExtractor()
    data = extractor.transform(data)

    data = data.drop(columns=SEQUENCE_COLUMNS, errors="ignore")
    data = data.drop(columns=DROP_COLUMNS, errors="ignore")

    return data
