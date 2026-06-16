from fastapi import FastAPI

app = FastAPI(title="Material Property Prediction API")


@app.get("/")
def root():
    return {"message": "Material Property Prediction API is running"}