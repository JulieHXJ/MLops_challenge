from fastapi import FastAPI
import pandas as pd

from challenge.api.schemas import MaterialInput, PredictionResponse
from challenge.api.model_loader import load_model_artifacts
from challenge.defs.utils.data_preprocessing_helper import build_feature_matrix


app = FastAPI(title="Injection Molding PVT Parameter Prediction API")

models, feature_columns, target_columns, target_metrics = load_model_artifacts()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {
        "model_name": "baseline_linear_regression",
        "model_version": "v1",
        "feature_columns": feature_columns,
        "target_columns": target_columns,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(input_data: MaterialInput):
    """
    take input list, predict each target with the best model + feature set combo,
    output the target values and the curve
    """
    input_df = pd.DataFrame([input_data.model_dump()])

    X = build_feature_matrix(input_df)
    X = X[feature_columns]

    predictions = {}

    for target, model in models.items():
        target_features = feature_columns_by_target[target]
        X_target = full_X[target_features]
        predictions[target] = float(model.predict(X_target)[0])

    pvt_curve = generate_pvt_curve(predictions)

    return {
        "predictions": predictions,
        "pvt_curve": pvt_curve,
        "model_info": {
            "model_strategy": "target_specific_models",
            "targets": TARGETS,
        },
    }