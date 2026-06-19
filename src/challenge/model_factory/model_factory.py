"""Model factory utilities."""

from collections.abc import Mapping
from typing import Any

from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor


class ModelFactory:
    """Factory for creating model instances and optional scaling pipelines."""
    # from xgboost import XGBRegressor

    REGISTRY: dict[str, Any] = {
        "linear": LinearRegression,
        "random_forest": RandomForestRegressor,
        "xgboost": XGBRegressor,
        "ridge": Ridge,
        "extra_trees": ExtraTreesRegressor,
        # "knn": KNeighborsRegressor,
    }

    SCALER_REGISTRY: dict[str, Any] = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
    }

    @classmethod
    def create(
        cls,
        model_name: str,
        model_params: Mapping[str, Any] | None = None,
        transformation: Mapping[str, list[str]] | None = None,
    ) -> RegressorMixin | Pipeline:
        """Create a configured model instance, optionally wrapped.

        in a Pipeline with a scaler via ColumnTransformer.

        Parameters
        ----------
        model_name : str
            The key matching an item in the REGISTRY dictionary.
        params : Mapping[str, Any] | None
            Optional keyword arguments for the model constructor.
        transformation : Mapping[str, list[str]] | None
            A mapping from scaler name (e.g., 'standard', 'minmax') to a list of feature columns.

        Returns
        -------
        RegressorMixin | Pipeline
            The instantiated model, or a Pipeline containing
            the column transformer and the model.

        """
        clean_name = str(model_name).strip()

        if clean_name not in cls.REGISTRY:
            valid_options = list(cls.REGISTRY.keys())
            raise ValueError(
                f"Unsupported model '{clean_name}'. "
                f"Available options: {list(cls.REGISTRY.keys())}"
            )

        base_model = cls.REGISTRY[model_name](**dict(model_params or {}))

        if scaler_name is None:
            return base_model

        if scaler_name not in cls.SCALER_REGISTRY:
            raise ValueError(
                f"Unsupported scaler '{scaler_name}'. "
                f"Available options: {list(cls.SCALER_REGISTRY.keys())}"
            )

        return Pipeline(
            steps=[
                ("scaler", cls.SCALER_REGISTRY[scaler_name]()),
                ("model", base_model),
            ]
        )
