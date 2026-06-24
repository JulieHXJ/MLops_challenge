

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class MaterialInput(BaseModel):
    f002: float
    f007: float
    f008: str
    f011: float
    f012: int
    f016: float
    f017: str
    f019: int
    f024: float
    f026: float
    f029: float
    f033: float
    f036: float
    f047: float
    f049: float
    f054: str
    f062: float
    f063: float
    f067: float
    f071: float
    f073: float
    f074: float
    f078: float
    f090: str
    f093: float


class TargetModelInfo(BaseModel):
    registered_model_name: str
    model_version: str | None = None
    model_alias: str = "champion"
    model_uri: str


class PredictionResponse(BaseModel):
    predictions: Dict[str, float]
    models: Dict[str, TargetModelInfo]
    target_metrics: Optional[Dict[str, Dict[str, float]]] = None
    pvt_curve: Optional[List[Dict[str, float]]] = None


class HealthResponse(BaseModel):
    status: str
    loaded_targets: List[str]
    num_models: int


class ModelInfoResponse(BaseModel):
    strategy: str
    models: Dict[str, TargetModelInfo]