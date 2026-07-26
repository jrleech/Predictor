# S&P 500 Prediction System

A machine learning application that predicts daily S&P 500 price movements (red/green days) using historical market data and advanced algorithms.

> **Trading agent:** this repo also contains a laddered dip-buy / rally-sell
> agent with a backtester, threshold optimizer, paper broker, and isolated
> options sleeve. See **[TRADING.md](TRADING.md)** — read the assessment at the
> top before funding anything.

## Overview

This project implements an ensemble machine learning approach combining **Random Forest**, **Support Vector Machines (SVM)**, and **Neural Networks** to predict whether the S&P 500 index will have an "up day" (green) or "down day" (red).

### Key Features

- **Multiple ML Models**: Random Forest, SVM, and Deep Neural Networks
- **Ensemble Predictions**: Combines predictions from all models with confidence scoring
- **Technical Indicators**: Implements moving averages, RSI, MACD, volatility, and more
- **Auto-scaling**: Automatic feature scaling for optimal model performance
- **Model Persistence**: Save and load trained models
- **Prediction History**: Track prediction accuracy over time

### Classification Criterion

- **Green Day**: Market up > 0.01%
- **Red Day**: Market up ≤ 0.01%

## Tech Stack

- **Python 3.9+**
- **scikit-learn**: Machine learning algorithms
- **TensorFlow/Keras**: Neural Network implementation
- **yfinance**: Market data fetching
- **pandas/numpy**: Data processing and numerical computing

## Project Structure

```
Predictor/
├── .github/
│   └── copilot-instructions.md    # Workspace configuration
├── data/                          # Historical data storage
│   └── ^GSPC_data.csv            # S&P 500 historical data
├── models/                        # Trained model artifacts
│   ├── random_forest.pkl
│   ├── svm.pkl
│   └── neural_network.h5
├── src/                          # Main application code
│   ├── __init__.py
│   ├── data_fetcher.py           # Data retrieval module
│   ├── feature_engineer.py       # Feature extraction
│   ├── model_trainer.py          # Model training
│   ├── predictor.py              # Prediction engine
│   └── main.py                   # Application entry point
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. **Clone or download the project**
   ```bash
   cd Predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Model

```python
from src.main import S500Predictor

# Initialize the application
app = S500Predictor()

# Train with 500 days of historical data
app.train_pipeline(days_back=500)

# Make a prediction
prediction = app.predict_next_day()
```

### Command Line Usage

```bash
python src/main.py
```

This will:
1. Fetch S&P 500 historical data (500 days)
2. Engineer technical features
3. Train all three models
4. Evaluate performance on test set
5. Save trained models
6. Make a prediction for the next trading day

## Output Example

```
NEXT DAY PREDICTION
==================================================
Prediction: GREEN
Confidence: 72.45%
Probability: 68.50%
==================================================
```

## Feature Engineering

The system automatically extracts the following features:

### Technical Indicators
- **Moving Averages**: 5, 10, 20, 50-day MA
- **RSI**: Relative Strength Index (14-period)
- **MACD**: Moving Average Convergence Divergence
- **Volatility**: 20-day standard deviation of returns
- **Price Changes**: Daily, 5-day, 10-day percentage changes
- **Volume Indicators**: Volume moving average and volume ratio

## Model Details

### Random Forest
- 100 decision trees
- Max depth: 15
- Min samples split: 5
- Handles feature importance naturally

### Support Vector Machine (SVM)
- Kernel: RBF (Radial Basis Function)
- C parameter: 1.0
- Probability estimates enabled

### Neural Network
- 4 hidden layers (128, 64, 32, 16 neurons)
- Dropout regularization (0.3, 0.3, 0.2)
- Adam optimizer
- Binary crossentropy loss
- ~50 epochs training

## Prediction Confidence

The system calculates confidence scores in two ways:

1. **Model Confidence**: Probability distance from 0.5 (50/50 threshold)
2. **Ensemble Confidence**: Average confidence across all three models

Higher confidence indicates more agreement among models.

## Model Evaluation Metrics

The system reports:
- **Accuracy**: Overall correctness
- **Precision**: True positives among predicted positives
- **Recall**: True positives among actual positives
- **F1-Score**: Harmonic mean of precision and recall

## Advanced Usage

### Load Existing Models

```python
app = S500Predictor()
app.load_and_predict()  # Loads saved models and makes prediction
```

### Access Prediction History

```python
prediction_history = app.predictor.get_prediction_history()
accuracy = app.predictor.calculate_accuracy_on_history(actual_labels)
```

### High-Confidence Predictions

```python
high_conf_predictions = app.predictor.get_high_confidence_predictions(threshold=0.7)
```

## Important Notes

⚠️ **Disclaimer**: This is an educational project. Past performance does not guarantee future results. Stock market predictions involve risk and should not be used as sole basis for investment decisions.

### Best Practices

1. **Regular Retraining**: Retrain models monthly with updated data
2. **Validation**: Always validate predictions against actual outcomes
3. **Risk Management**: Use predictions as one input among many
4. **Data Quality**: Ensure good internet connection for data fetching

## Troubleshooting

### "No data found" error
- Check internet connection
- Verify yfinance can access market data
- Try with more recent dates

### Memory issues with Neural Network
- Reduce batch size in training
- Reduce number of epochs
- Use smaller datasets for initial testing

### Poor accuracy
- Ensure at least 3-6 months of training data
- Check if market conditions have changed significantly
- Retrain with recent data

## Future Enhancements

- [ ] Additional features: earnings, economic indicators
- [ ] LSTM models for temporal pattern recognition
- [ ] Multi-timeframe predictions (intraday, weekly)
- [ ] Real-time prediction API
- [ ] Web dashboard for visualization
- [ ] Automated retraining pipeline
- [ ] Risk scoring and portfolio allocation

## License

This project is provided as-is for educational purposes.

## Contributing

Contributions are welcome! Areas for improvement:
- Additional ML models
- More technical indicators
- Better visualization
- Performance optimization

## Questions?

For questions or issues, review the code documentation and docstrings in each module.
