

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.predict_pretransaction import predict_transaction


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="FinGuard AI API",
    description="AI-powered financial transaction fraud detection API",
    version="1.0.0"
)


# ==========================================
# 2. ENABLE CORS FOR REACT FRONTEND
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://finguard-ai-1-oqf4.onrender.com"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 3. REQUEST VALIDATION
# ==========================================

class TransactionRequest(BaseModel):

    step: int = Field(ge=0)

    amount: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    oldbalance_org: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    oldbalance_dest: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    transaction_type: Literal[
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"
    ]


# ==========================================
# 4. RESPONSE FORMAT
# ==========================================

class PredictionResponse(BaseModel):

    prediction: Literal["FRAUD", "LEGITIMATE"]

    fraud_probability: float

    fraud_probability_percent: float

    threshold: float

    transaction_type: str


# ==========================================
# 5. ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to FinGuard AI",
        "status": "API is running",
        "version": "1.0.0"
    }


# ==========================================
# 6. HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "Logistic Regression",
        "threshold": 0.0094
    }


# ==========================================
# 7. FRAUD PREDICTION ENDPOINT
# ==========================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: TransactionRequest):

    try:

        result = predict_transaction(
            step=request.step,
            amount=request.amount,
            oldbalance_org=request.oldbalance_org,
            oldbalance_dest=request.oldbalance_dest,
            transaction_type=request.transaction_type
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


