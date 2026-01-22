# Classification Pipeline (ML + FastAPI + Firebase)

An end to end **machine learning classification pipeline** built with **Scikit learn**, served using **FastAPI**, validated using **Pydantic schemas**, tested with **Pytest**, and connected to **Firebase Firestore** for storing prediction records (input + output + timestamp).

This project demonstrates how to take a classification model from training stage to a fully working backend API service with database storage.

---

## Pipeline Overview

### 1. Model Training
- Data preprocessing pipeline using:
  - `StandardScaler` for numeric features
  - `OneHotEncoder` for categorical features
- Classification model using `LogisticRegression`
- Model is trained and exported as:
  - `model.joblib`

### 2. API Service
- FastAPI backend with endpoints:
  - `GET /` (welcome message)
  - `GET /health` (health check, confirms model loaded)
  - `POST /predict` (predict class + probabilities)

### 3. Validation Layer
- `schemas.py` uses Pydantic to enforce strict validation:
  - correct types
  - numeric ranges
  - restricted category values using `Literal`
  - extra fields rejected using `extra="forbid"`

### 4. Database Integration (Firebase)
- Firebase Admin SDK is used in backend
- Every prediction is stored in Firestore:
  - input data
  - predicted class
  - probabilities
  - timestamp

### 5. Testing
- `pytest` based tests for:
  - valid prediction flow
  - missing field validation
  - wrong datatype validation
  - invalid category validation
  - extra field rejection

---

## Tech Stack
- Python
- Scikit learn
- FastAPI
- Uvicorn
- Pydantic
- Pytest
- Firebase Admin SDK
- Firestore

---

## Project Structure

Classification Pipeline/
│── training.py # trains model + saves model.joblib
│── model.joblib # saved trained model
│── main.py # FastAPI app (API endpoints)
│── schemas.py # Pydantic validation schemas
│── firebase_config.py # Firestore connection setup
│── test_predict.py # Pytest test cases
│── serviceAccountKey.json # Firebase key (DO NOT upload to GitHub)
│── requirements.txt

---

## Installation and Setup

### 1. Clone repository
```bash
git clone <repo-url>
cd Classification-Pipeline
