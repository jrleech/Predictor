"""Main application entry point"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_fetcher import DataFetcher
from feature_engineer import FeatureEngineer
from model_trainer import ModelTrainer
from predictor import Predictor
import warnings

warnings.filterwarnings('ignore')


class S500Predictor:
    """Main application class for S&P 500 prediction"""
    
    def __init__(self):
        """Initialize the predictor application"""
        self.data_fetcher = DataFetcher()
        self.feature_engineer = FeatureEngineer()
        self.model_trainer = ModelTrainer()
        self.predictor = None
        self.data = None
    
    def train_pipeline(self, days_back=500):
        """
        Complete training pipeline
        
        Args:
            days_back (int): Number of days of historical data to fetch
        """
        print("=" * 60)
        print("S&P 500 PREDICTION MODEL - TRAINING PIPELINE")
        print("=" * 60)
        
        # Fetch data
        print("\n[1/5] Fetching historical data...")
        self.data = self.data_fetcher.fetch_data(days_back=days_back)
        
        if self.data is None:
            print("Failed to fetch data. Exiting.")
            return
        
        self.data_fetcher.add_daily_return()
        self.data_fetcher.add_target_label()
        self.data = self.data_fetcher.get_data()
        self.data_fetcher.save_data()
        
        # Engineer features
        print("\n[2/5] Engineering features...")
        self.data = self.feature_engineer.engineer_features(self.data)
        
        # Prepare data
        print("\n[3/5] Preparing data for training...")
        X_train, X_test, y_train, y_test = self.feature_engineer.prepare_for_training(self.data)
        
        # Train models
        print("\n[4/5] Training models...")
        self.model_trainer.train_all_models(X_train, y_train, X_test, y_test)
        
        # Save models
        print("\n[5/5] Saving models...")
        self.model_trainer.save_models()
        
        # Initialize predictor
        self.predictor = Predictor(
            rf_model=self.model_trainer.rf_model,
            svm_model=self.model_trainer.svm_model,
            nn_model=self.model_trainer.nn_model,
            scaler=self.feature_engineer.scaler
        )
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 60)
    
    def predict_next_day(self):
        """
        Make prediction for next trading day
        
        Returns:
            dict: Prediction with confidence score
        """
        if self.predictor is None:
            print("Model not trained. Run train_pipeline() first.")
            return None
        
        if self.data is None:
            print("No data available. Run train_pipeline() first.")
            return None
        
        # Get most recent features
        recent_data = self.data.tail(1)
        features = self.feature_engineer.features_list
        X_latest = recent_data[features].values
        X_scaled = self.feature_engineer.scaler.transform(X_latest)
        
        # Make prediction
        prediction = self.predictor.predict_single(X_scaled)
        
        print("\n" + "=" * 60)
        print("NEXT DAY PREDICTION")
        print("=" * 60)
        print(f"Prediction: {prediction['prediction_label']}")
        print(f"Confidence: {prediction['confidence']:.2%}")
        print(f"Probability: {prediction['average_probability']:.2%}")
        print("=" * 60)
        
        return prediction
    
    def load_and_predict(self):
        """Load trained models and make prediction"""
        print("\n" + "=" * 60)
        print("S&P 500 PREDICTION MODEL - PREDICTION MODE")
        print("=" * 60)
        
        # Load data
        print("\n[1/3] Loading historical data...")
        self.data_fetcher.load_data()
        self.data = self.data_fetcher.get_data()
        
        if self.data is None:
            print("No saved data found. Run training first.")
            return
        
        # Engineer features (need to recreate for scaling)
        print("\n[2/3] Preparing features...")
        self.data = self.feature_engineer.engineer_features(self.data)
        X_train, X_test, y_train, y_test = self.feature_engineer.prepare_for_training(self.data)
        
        # Load models
        print("\n[3/3] Loading trained models...")
        self.model_trainer.load_models()
        
        self.predictor = Predictor(
            rf_model=self.model_trainer.rf_model,
            svm_model=self.model_trainer.svm_model,
            nn_model=self.model_trainer.nn_model,
            scaler=self.feature_engineer.scaler
        )
        
        print("\n" + "=" * 60)
        print("MODELS LOADED SUCCESSFULLY")
        print("=" * 60)
        
        # Make prediction
        return self.predict_next_day()


def main():
    """Main entry point"""
    app = S500Predictor()
    
    # Train the model
    app.train_pipeline(days_back=500)
    
    # Make a prediction
    app.predict_next_day()


if __name__ == "__main__":
    main()
