"""Module for training machine learning models"""

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

try:
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not available. Neural Network model will be skipped.")


class ModelTrainer:
    """Trains and manages multiple ML models"""
    
    def __init__(self, models_dir="models"):
        """
        Initialize ModelTrainer
        
        Args:
            models_dir (str): Directory to store trained models
        """
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        
        self.rf_model = None
        self.svm_model = None
        self.nn_model = None
        
        self.metrics = {}
    
    def train_random_forest(self, X_train, y_train, **kwargs):
        """
        Train Random Forest model
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            **kwargs: Additional parameters for RandomForestClassifier
            
        Returns:
            RandomForestClassifier: Trained model
        """
        print("Training Random Forest model...")
        
        params = {
            'n_estimators': 100,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            'n_jobs': -1
        }
        params.update(kwargs)
        
        self.rf_model = RandomForestClassifier(**params)
        self.rf_model.fit(X_train, y_train)
        
        print("Random Forest training completed")
        return self.rf_model
    
    def train_svm(self, X_train, y_train, **kwargs):
        """
        Train Support Vector Machine model
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            **kwargs: Additional parameters for SVC
            
        Returns:
            SVC: Trained model
        """
        print("Training SVM model...")
        
        params = {
            'kernel': 'rbf',
            'C': 1.0,
            'gamma': 'scale',
            'probability': True,
            'random_state': 42
        }
        params.update(kwargs)
        
        self.svm_model = SVC(**params)
        self.svm_model.fit(X_train, y_train)
        
        print("SVM training completed")
        return self.svm_model
    
    def train_neural_network(self, X_train, y_train, X_test, y_test, epochs=50, batch_size=32):
        """
        Train Neural Network model
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            
        Returns:
            keras.Model: Trained model
        """
        if not TENSORFLOW_AVAILABLE:
            print("Neural Network skipped: TensorFlow not available")
            return None
        
        print("Training Neural Network model...")
        
        input_dim = X_train.shape[1]
        
        self.nn_model = keras.Sequential([
            layers.Dense(128, activation='relu', input_dim=input_dim),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        self.nn_model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.nn_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        print("Neural Network training completed")
        return self.nn_model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            model_name (str): Name of the model
            
        Returns:
            dict: Evaluation metrics
        """
        if hasattr(model, 'predict'):
            if TENSORFLOW_AVAILABLE:
                try:
                    if isinstance(model, keras.Model):
                        y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
                    else:
                        y_pred = model.predict(X_test)
                except:
                    y_pred = model.predict(X_test)
            else:
                y_pred = model.predict(X_test)
        else:
            y_pred = model(X_test).numpy() > 0.5
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0)
        }
        
        self.metrics[model_name] = metrics
        
        print(f"\n{model_name} Performance:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        
        return metrics
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """
        Train all models
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
        """
        print("=" * 50)
        print("Training all models...")
        print("=" * 50)
        
        # Train Random Forest
        self.train_random_forest(X_train, y_train)
        self.evaluate_model(self.rf_model, X_test, y_test, "Random Forest")
        
        # Train SVM
        self.train_svm(X_train, y_train)
        self.evaluate_model(self.svm_model, X_test, y_test, "SVM")
        
        # Train Neural Network
        nn_result = self.train_neural_network(X_train, y_train, X_test, y_test)
        if nn_result is not None:
            self.evaluate_model(self.nn_model, X_test, y_test, "Neural Network")
    
    def save_models(self):
        """Save all trained models"""
        if self.rf_model:
            joblib.dump(self.rf_model, os.path.join(self.models_dir, 'random_forest.pkl'))
            print("Random Forest model saved")
        
        if self.svm_model:
            joblib.dump(self.svm_model, os.path.join(self.models_dir, 'svm.pkl'))
            print("SVM model saved")
        
        if self.nn_model and TENSORFLOW_AVAILABLE:
            self.nn_model.save(os.path.join(self.models_dir, 'neural_network.h5'))
            print("Neural Network model saved")
    
    def load_models(self):
        """Load all trained models"""
        rf_path = os.path.join(self.models_dir, 'random_forest.pkl')
        if os.path.exists(rf_path):
            self.rf_model = joblib.load(rf_path)
            print("Random Forest model loaded")
        
        svm_path = os.path.join(self.models_dir, 'svm.pkl')
        if os.path.exists(svm_path):
            self.svm_model = joblib.load(svm_path)
            print("SVM model loaded")
        
        if TENSORFLOW_AVAILABLE:
            nn_path = os.path.join(self.models_dir, 'neural_network.h5')
            if os.path.exists(nn_path):
                self.nn_model = keras.models.load_model(nn_path)
                print("Neural Network model loaded")
    
    def get_metrics(self):
        """Get evaluation metrics for all models"""
        return self.metrics
