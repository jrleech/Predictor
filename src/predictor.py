"""Module for making predictions with confidence scores"""

import numpy as np

try:
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    TENSORFLOW_AVAILABLE = False


class Predictor:
    """Makes predictions with confidence scores"""
    
    def __init__(self, rf_model=None, svm_model=None, nn_model=None, scaler=None):
        """
        Initialize Predictor
        
        Args:
            rf_model: Trained Random Forest model
            svm_model: Trained SVM model
            nn_model: Trained Neural Network model
            scaler: Fitted StandardScaler for features
        """
        self.rf_model = rf_model
        self.svm_model = svm_model
        self.nn_model = nn_model
        self.scaler = scaler
        self.predictions_history = []
    
    def predict_rf(self, X):
        """
        Predict with Random Forest
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            tuple: (predictions, probabilities)
        """
        if self.rf_model is None:
            return None, None
        
        predictions = self.rf_model.predict(X)
        probabilities = self.rf_model.predict_proba(X)
        
        return predictions, probabilities
    
    def predict_svm(self, X):
        """
        Predict with SVM
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            tuple: (predictions, probabilities)
        """
        if self.svm_model is None:
            return None, None
        
        predictions = self.svm_model.predict(X)
        probabilities = self.svm_model.predict_proba(X)
        
        return predictions, probabilities
    
    def predict_nn(self, X):
        """
        Predict with Neural Network
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            tuple: (predictions, probabilities)
        """
        if self.nn_model is None or not TENSORFLOW_AVAILABLE:
            return None, None
        
        probs = self.nn_model.predict(X, verbose=0)
        predictions = (probs > 0.5).astype(int).flatten()
        
        return predictions, probs
    
    def ensemble_prediction(self, X):
        """
        Make ensemble prediction from all models
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            dict: Prediction results with confidence scores
        """
        rf_pred, rf_prob = self.predict_rf(X)
        svm_pred, svm_prob = self.predict_svm(X)
        nn_pred, nn_prob = self.predict_nn(X)
        
        results = []
        
        for i in range(len(X)):
            # Gather individual predictions
            predictions = []
            confidences = []
            
            if rf_pred is not None:
                predictions.append(rf_pred[i])
                confidences.append(rf_prob[i][1])  # Probability of green day (class 1)
            
            if svm_pred is not None:
                predictions.append(svm_pred[i])
                confidences.append(svm_prob[i][1])
            
            if nn_pred is not None:
                predictions.append(nn_pred[i])
                confidences.append(nn_prob[i][0] if len(nn_prob[i]) == 1 else nn_prob[i][1])
            
            # Ensemble vote
            final_prediction = int(np.mean(predictions) > 0.5)
            avg_confidence = np.mean(confidences)
            
            # Calculate confidence as distance from 0.5
            confidence_score = abs(avg_confidence - 0.5) * 2  # Scale to 0-1
            
            result = {
                'prediction': final_prediction,
                'prediction_label': 'GREEN' if final_prediction == 1 else 'RED',
                'confidence': confidence_score,
                'average_probability': avg_confidence,
                'rf_confidence': rf_prob[i][1] if rf_pred is not None else None,
                'svm_confidence': svm_prob[i][1] if svm_pred is not None else None,
                'nn_confidence': nn_prob[i][0] if nn_pred is not None else None
            }
            
            results.append(result)
            self.predictions_history.append(result)
        
        return results if len(results) > 1 else results[0]
    
    def predict_single(self, X_single):
        """
        Make a single prediction
        
        Args:
            X_single (np.ndarray): Single sample features
            
        Returns:
            dict: Prediction with confidence score
        """
        if len(X_single.shape) == 1:
            X_single = X_single.reshape(1, -1)
        
        return self.ensemble_prediction(X_single)
    
    def get_prediction_history(self):
        """Get history of all predictions"""
        return self.predictions_history
    
    def calculate_accuracy_on_history(self, actual_labels):
        """
        Calculate prediction accuracy based on history
        
        Args:
            actual_labels (list): True labels for past predictions
            
        Returns:
            float: Accuracy score
        """
        if len(self.predictions_history) == 0:
            return 0.0
        
        correct = 0
        for i, pred in enumerate(self.predictions_history):
            if pred['prediction'] == actual_labels[i]:
                correct += 1
        
        accuracy = correct / len(self.predictions_history)
        return accuracy
    
    def get_high_confidence_predictions(self, threshold=0.7):
        """
        Get predictions above confidence threshold
        
        Args:
            threshold (float): Confidence threshold (0-1)
            
        Returns:
            list: High confidence predictions
        """
        return [p for p in self.predictions_history if p['confidence'] >= threshold]
