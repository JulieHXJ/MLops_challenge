"""Model factory utilities."""

from collections.abc import Mapping
from typing import Any

from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class ModelFactory:
    """Factory for creating model instances and optional scaling pipelines."""

    REGISTRY: dict[str, Any] = {
        "random_forest": RandomForestRegressor,
        "xgboost": XGBRegressor,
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
        scaler_name: str | None = "standard",
    ) -> RegressorMixin | Pipeline:
        """Create a configured model instance, optionally wrapped in a Pipeline with a scaler.

        Parameters
        ----------
        model_name : str
            The key matching an item in the REGISTRY dictionary.
        params : Mapping[str, Any] | None
            Optional keyword arguments for the model constructor.
        scaler_name : str | None
            The key matching an item in the SCALER_REGISTRY dictionary. If None, no scaler is used.

        Returns
        -------
        RegressorMixin | Pipeline
            The instantiated model, or a Pipeline containing the scaler and the model.
        """
        clean_name = str(model_name).strip()

        if clean_name not in cls.REGISTRY:
            valid_options = list(cls.REGISTRY.keys())
            raise ValueError(
                f"Unsupported model '{clean_name}'. "
                f"Available options: {valid_options}"
            )

        kw_args = dict(params) if params else {}
        base_model = cls.REGISTRY[clean_name](**kw_args)

        if clean_name.startswith("multiout_"):
            model_instance = MultiOutputRegressor(base_model)
        else:
            model_instance = base_model
            
        if scaler_name:
            clean_scaler = str(scaler_name).strip().lower()
            if clean_scaler not in cls.SCALER_REGISTRY:
                valid_scalers = list(cls.SCALER_REGISTRY.keys())
                raise ValueError(
                    f"Unsupported scaler '{clean_scaler}'. "
                    f"Available options: {valid_scalers}"
                )
            
            scaler_instance = cls.SCALER_REGISTRY[clean_scaler]()
            return Pipeline(steps=[
                ("scaler", scaler_instance),
                ("model", model_instance)
            ])
            
        return model_instance
