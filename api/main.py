from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI, HTTPException

from api.schemas import CustomerInput, PredictionOutput

from src.logger import get_logger
from src.preprocessing import clean_data
from src.predict import load_model, predict


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Customer Churn API")

    app.state.model = load_model()

    logger.info("Model loaded successfully")

    yield

    logger.info("Shutting down Customer Churn API")

    del app.state.model


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using XGBoost.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": app.state.model is not None
    }


@app.post(
    "/predict",
    response_model=PredictionOutput
)
def predict_churn(customer: CustomerInput):

    logger.info("Prediction request received")

    df = pd.DataFrame(
        [customer.model_dump()]
    )

    try:
        df = clean_data(df)

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    try:

        results = predict(
            df,
            app.state.model
        )

        return PredictionOutput(
            churn_probability=float(
                results["churn_probability"].iloc[0]
            ),
            churn_prediction=int(
                results["churn_prediction"].iloc[0]
            )
        )

    except Exception as error:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        ) from error