# FinGuard AI – Financial Fraud Detection System

An AI-powered financial transaction fraud detection system that analyzes transaction details and identifies potentially fraudulent activity using Machine Learning.

## Overview

FinGuard AI is a machine learning project designed to detect potentially fraudulent financial transactions.

The system uses transaction information such as transaction amount, transaction type, and account balances to estimate fraud probability and classify transactions as FRAUD or LEGITIMATE.

It includes a trained machine learning model, a FastAPI backend, and a React-based dashboard.

## Key Features

- Machine learning-based fraud prediction.
- Transaction-level fraud probability.
- Custom decision threshold based on business costs.
- FastAPI prediction endpoint.
- React dashboard for transaction analysis.
- Input validation and error handling.
- Automated API tests.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Model Persistence | Joblib |
| Backend | FastAPI, Uvicorn |
| Validation | Pydantic |
| Frontend | React, Vite, JavaScript |
| Testing | Pytest |
| Visualization | Matplotlib, Seaborn |

## Dataset

This project uses the PaySim financial transaction dataset.

- Original records: 6,362,620
- Original features: 11
- Fraudulent transactions: 8,213
- Legitimate transactions: 6,354,407

The dataset contains highly imbalanced transaction classes, making fraud detection a challenging classification problem.

Raw and processed datasets are excluded from this GitHub repository because of their large file sizes.

## Machine Learning Approach

The project explores multiple machine learning experiments and uses a Random Forest as the final pre-transaction model, with Logistic Regression as the baseline.

### Feature Engineering

The model uses 10 pre-transaction features:

- Transaction step
- Transaction amount
- Original account balance
- Destination account balance
- Log-transformed transaction amount
- CASH_IN indicator
- CASH_OUT indicator
- DEBIT indicator
- PAYMENT indicator
- TRANSFER indicator

The Random Forest uses unscaled features. It is trained on all fraud cases and a sample of legitimate transactions from the earlier time steps.

### Decision Threshold Optimization

Instead of relying on the default classification threshold, the project uses a business-cost-based threshold.

- Cost of a missed fraudulent transaction: ₹1,000,000
- Cost of a false fraud alert: ₹100
- Selected decision threshold: 0.66 (chosen on chronological validation data)

This approach prioritizes detecting fraudulent transactions while accounting for the financial impact of classification errors.

## Model Evaluation

Final test-set results at the selected threshold:

| Metric | Result |
|---|---:|
| True Positives | 1,654 |
| True Negatives | 117,605 |
| False Positives | 4,321 |
| False Negatives | 0 |
| Precision | 0.2768 |
| Recall | 1.0000 |
| F1 Score | 0.4336 |
| PR-AUC | 0.9321 |
| Business Cost | ₹432,100 |

**Important:** PaySim is simulated data, so 100% recall should not be expected on real transactions. Most alerts are still false positives. This demonstrates the trade-off between fraud detection and unnecessary transaction alerts. Further optimization is required before any real-world deployment.

## System Architecture

```text
              User
               |
               v
       React Dashboard
               |
               v
        FastAPI Backend
               |
               v
     Input Validation
          (Pydantic)
               |
               v
     Prediction Pipeline
               |
               v
     Random Forest
               |
               v
     Fraud Probability
               |
               v
     Threshold Comparison
               |
               v
      Prediction Result
```

## Project Structure

```text
FinGuard-AI/
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── models/
│   └── random_forest_validation.joblib
│
├── notebooks/
│
├── src/
│   ├── api.py
│   ├── predict_pretransaction.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── pretransaction_features.py
│   └── model development and evaluation scripts
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/choudharyanushka2323-sudo/FinGuard-AI
cd FinGuard-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Backend

Run from the project root:

```bash
python -m uvicorn src.api:app --reload
```

Backend URL:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend URL:

`http://localhost:5173`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | API health check |
| POST | `/predict` | Predict transaction fraud |

### Example Prediction Request

```json
{
  "step": 100,
  "amount": 5000,
  "oldbalance_org": 10000,
  "oldbalance_dest": 2000,
  "transaction_type": "TRANSFER"
}
```

The prediction response includes:

- Prediction label
- Fraud probability
- Fraud probability percentage
- Decision threshold
- Transaction type

## Running Tests

Run the automated API tests from the project root:

```bash
python -m pytest tests/test_api.py -v
```

The current test suite contains 8 passing API tests covering endpoints, valid predictions, and invalid input handling.

## Current Limitations

- The model generates a high number of false-positive alerts.
- The project has not been validated for real-world financial deployment.
- The dataset is historical and simulated.
- Additional model optimization and production-level monitoring are required.

## Future Improvements

- Improve precision while maintaining strong fraud recall.
- Experiment with advanced classification algorithms.
- Improve false-positive reduction.
- Add model monitoring and performance tracking.
- Deploy the application to a cloud platform.

## Project Status

The machine learning pipeline, prediction API, React dashboard, and initial automated testing have been implemented.

Documentation and GitHub preparation are in progress.

---

**FinGuard AI — Exploring Machine Learning for Financial Fraud Detection.**

## Live Deployment

- **Frontend Dashboard:** https://finguard-ai-1-oqf4.onrender.com
- **Backend API:** https://finguard-ai-1w8h.onrender.com
- **API Documentation:** https://finguard-ai-1w8h.onrender.com/docs
- **Health Check:** https://finguard-ai-1w8h.onrender.com/health

