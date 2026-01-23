# S&P 500 Prediction Project - Copilot Instructions

## Project Overview
This is a machine learning application that predicts daily S&P 500 price movements (red/green days) using historical data and advanced ML algorithms (Random Forest, SVM, Neural Networks).

## Tech Stack
- Python 3.9+
- scikit-learn for ML models
- TensorFlow for Neural Networks
- yfinance for market data
- pandas/numpy for data processing

## Key Features
- Fetches historical S&P 500 data
- Extracts technical indicators and features
- Trains multiple ML models
- Provides confidence scores for predictions
- Learns from previous predictions

## Project Structure
```
Predictor/
├── data/              # Historical data storage
├── models/            # Trained model artifacts
├── src/               # Main application code
│   ├── data_fetcher.py
│   ├── feature_engineer.py
│   ├── model_trainer.py
│   ├── predictor.py
│   └── main.py
├── requirements.txt
└── README.md
```
