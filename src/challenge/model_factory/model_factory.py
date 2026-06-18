"""Model factory utilities."""

from collections.abc import Mapping
from typing import Any

from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor


class ModelFactory:
    """Factory for creating model instances from a single registry map."""

    REGISTRY: dict[str, Any] = {
        "multiout_linear": LinearRegression,
        "multiout_random_forest": RandomForestRegressor,
        "multiout_xgboost": XGBRegressor,
    }

    @classmethod
    def create(
        cls,
        model_name: str,
        params: Mapping[str, Any] | None = None,
    ) -> RegressorMixin:
        """Create a configured model instance from the single registry.

        Parameters
        ----------
        model_name : str
            The key matching an item in the REGISTRY dictionary.
        params : Mapping[str, Any] | None
            Optional keyword arguments for the model constructor.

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
            return MultiOutputRegressor(base_model)

        return base_model
