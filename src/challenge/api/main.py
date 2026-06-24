from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from challenge.api.model_loader import (
    load_champion_models,
    get_champion_model_info,
)
from challenge.api.schemas import (
    HealthResponse,
    MaterialInput,
    ModelInfoResponse,
    PredictionResponse,
    TargetModelInfo,
)
from challenge.defs.utils.config import TARGETS
from challenge.defs.utils.data_preprocessing_helper import split_range_columns
from challenge.defs.utils.curve_feature_engineering import CurveFeatureExtractor


models = {}
model_infos = {}

DROP_FROM_API_INPUT = [
    "f005",
    "f052",
    "f088",
    "f014",
    "f059",
]

def build_feature_matrix(input_df: pd.DataFrame) -> pd.DataFrame:
    """
    Temporary placeholder.

    TODO:
    Replace this with the real feature engineering pipeline.
    """
    return input_df.copy()


def build_feature_matrix(input_df: pd.DataFrame) -> pd.DataFrame:
    data = input_df.copy()

    data = data.drop(columns=DROP_FROM_API_INPUT, errors="ignore")
    data = split_range_columns(data) # split and drop 008 & 054

    data = CurveFeatureExtractor().transform(data)
    data = data.drop(columns=TARGETS, errors="ignore")

    return data

@asynccontextmanager
async def lifespan(app: FastAPI):
    global models, model_infos

    models = load_champion_models(targets=TARGETS, alias="champion")
    model_infos = get_champion_model_info(targets=TARGETS, alias="champion")

    yield

    models.clear()
    model_infos.clear()




app = FastAPI(title="Injection Molding PVT Parameter Prediction API", lifespan=lifespan,)


def _build_model_info() -> dict[str, TargetModelInfo]:
    return {
        target: TargetModelInfo(**info)
        for target, info in model_infos.items()
    }


def _predict_all_targets(X_model_ready: pd.DataFrame) -> dict[str, float]:
    """
    Run all target-wise champion models and collect predictions.

    Each model is an MLflow pyfunc model.
    Each one returns one target column.
    """

    predictions = {}

    for target, model in models.items():
        pred = model.predict(X_model_ready)

        if isinstance(pred, pd.DataFrame):
            predictions[target] = float(pred[target].iloc[0])
        else:
            predictions[target] = float(pred[0])

    return predictions


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        loaded_targets=list(models.keys()),
        num_models=len(models),
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    return ModelInfoResponse(
        strategy="target_wise_champion_models",
        models=_build_model_info(),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(input_data: MaterialInput):

    try:
        input_df = pd.DataFrame([input_data.model_dump()])
        X_model_ready = build_feature_matrix(input_df)

        predictions = _predict_all_targets(X_model_ready)

        # Optional.
        # pvt_curve = generate_pvt_curve(predictions)

        return PredictionResponse(
            predictions=predictions,
            models=_build_model_info(),
            # pvt_curve=pvt_curve,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc