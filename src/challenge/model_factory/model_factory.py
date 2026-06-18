"""Model factory utilities."""

from collections.abc import Mapping
from typing import Any

from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor


class ModelFactory:
    """Factory for creating model instances and optional scaling pipelines."""

    REGISTRY: dict[str, Any] = {
        "multiout_linear": LinearRegression,
        "multiout_random_forest": RandomForestRegressor,
        "multiout_xgboost": XGBRegressor,
    }

    SCALER_REGISTRY: dict[str, Any] = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
    }

    @classmethod
    def create(
        cls,
        model_name: str,
        params: Mapping[str, Any] | None = None,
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
                f"Available options: {valid_options}"
            )

        kw_args = dict(params) if params else {}
        kw_args.pop("scaler_name", None)
        base_model = cls.REGISTRY[clean_name](**kw_args)

        if clean_name.startswith("multiout_"):
            model_instance = MultiOutputRegressor(base_model)
        else:
            model_instance = base_model

        if transformation:
            transformers = []
            for scaler_key, columns in transformation.items():
                if not columns:
                    continue
                clean_scaler = str(scaler_key).strip().lower()
                if clean_scaler not in cls.SCALER_REGISTRY:
                    valid_scalers = list(cls.SCALER_REGISTRY.keys())
                    raise ValueError(
                        f"Unsupported scaler '{clean_scaler}'. "
                        f"Available options: {valid_scalers}"
                    )
                scaler_instance = cls.SCALER_REGISTRY[clean_scaler]()
                transformers.append((clean_scaler, scaler_instance, columns))
            
            if transformers:
                preprocessor = ColumnTransformer(
                    transformers=transformers,
                    remainder="passthrough"
                )
                return Pipeline(
                    steps=[("preprocessor", preprocessor), ("model", model_instance)]
                )

        return model_instance
