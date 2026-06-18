from pydantic import BaseModel, Field
from typing import Optional, Dict, List

class MaterialInput(BaseModel):
    f002: float
    f007: float
    f008: str
    f011: float
    f012: int
    f014: Optional[float] = None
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
    f059: Optional[float] = None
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
    model_name: str
    model_version: str
    model_alias: str = "champion"


class PredictionResponse(BaseModel):
    predictions: Dict[str, float]
    models: Dict[str, TargetModelInfo]
    target_metrics: Optional[Dict[str, Dict[str, float]]] = None
    pvt_curve: Optional[List[Dict[str, float]]] = None