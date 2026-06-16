"""Main API definition for the Material Property Prediction Challenge."""

from fastapi import FastAPI

app = FastAPI(title="Material Property Prediction API")


@app.get("/")
def root():
    """Root endpoint to verify that the API is running."""
    return {"message": "Material Property Prediction API is running"}
