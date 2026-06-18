import pandas as pd

from challenge.defs.utils.config import TARGETS, RANGE_COLUMNS, SEQUENCE_COLUMNS
from challenge.defs.utils.curve_feature_engineering import CurveFeatureExtractor

DROP_COLUMNS = TARGETS + ["source_file", "flag_f012"]

def split_range_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    split ranged features f008 & f054 into low & high numeric features
    """
    data = df.copy()

    for col in RANGE_COLUMNS:
        data[[f"{col}_low", f"{col}_high"]] = (
            data[col].str.split("-", expand=True).astype(float)
        )

    data = data.drop(columns=RANGE_COLUMNS, inplace=True)

    return data


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    data = split_range_columns(df)

    extractor = CurveFeatureExtractor()
    data = extractor.transform(data)

    data = data.drop(columns=SEQUENCE_COLUMNS, errors="ignore")
    data = data.drop(columns=DROP_COLUMNS, errors="ignore")

    return data