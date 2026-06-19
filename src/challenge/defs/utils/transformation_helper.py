"""module provides helper functions for feature transformation."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def build_transformer(
    transformation_cfg: dict,
) -> ColumnTransformer:
    """Build a column transformer for feature scaling."""
    transformers = []

    standard_cols = transformation_cfg.get(
        "standard_scale",
        [],
    )

    minmax_cols = transformation_cfg.get(
        "minmax_scale",
        [],
    )

    if standard_cols:
        transformers.append(
            (
                "standard",
                StandardScaler(),
                standard_cols,
            )
        )

    if minmax_cols:
        transformers.append(
            (
                "minmax",
                MinMaxScaler(),
                minmax_cols,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def fit_transform_features(
    X: pd.DataFrame,
    transformation_cfg: dict,
):
    """Fit transformer on train data only."""
    transformer = build_transformer(transformation_cfg)

    transformed = transformer.fit_transform(X)

    X_processed = pd.DataFrame(
        transformed,
        columns=transformer.get_feature_names_out(),
        index=X.index,
    )

    return X_processed, transformer


def transform_features(
    X: pd.DataFrame,
    transformer,
):
    """Apply previously fitted transformer."""
    transformed = transformer.transform(X)

    return pd.DataFrame(
        transformed,
        columns=transformer.get_feature_names_out(),
        index=X.index,
    )
