"""Module for feature engineering and data preparation"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


class FeatureEngineer:
    """Handles feature extraction and engineering for ML models"""
    
    def __init__(self):
        """Initialize FeatureEngineer"""
        self.scaler = StandardScaler()
        self.features_list = []
    
    def add_moving_averages(self, data, windows=[5, 10, 20, 50]):
        """
        Add moving average indicators
        
        Args:
            data (pd.DataFrame): Input data with close prices
            windows (list): Window sizes for moving averages
            
        Returns:
            pd.DataFrame: Data with MA features
        """
        # Find the closing price column
        close_col = None
        for col in data.columns:
            if 'close' in col.lower():
                close_col = col
                break
        
        if close_col is None:
            print("Error: No close price column found")
            return data
        
        for window in windows:
            data[f'MA_{window}'] = data[close_col].rolling(window=window).mean()
            self.features_list.append(f'MA_{window}')
        
        return data
    
    def add_volatility(self, data, window=20):
        """
        Add volatility indicator
        
        Args:
            data (pd.DataFrame): Input data
            window (int): Rolling window for std dev
            
        Returns:
            pd.DataFrame: Data with volatility features
        """
        data['Volatility'] = data['Daily_Return'].rolling(window=window).std()
        self.features_list.append('Volatility')
        return data
    
    def add_rsi(self, data, window=14):
        """
        Add Relative Strength Index
        
        Args:
            data (pd.DataFrame): Input data with 'Daily_Return'
            window (int): RSI window
            
        Returns:
            pd.DataFrame: Data with RSI feature
        """
        delta = data['Daily_Return'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        self.features_list.append('RSI')
        return data
    
    def add_macd(self, data, fast=12, slow=26, signal=9):
        """
        Add MACD indicator
        
        Args:
            data (pd.DataFrame): Input data with close prices
            fast (int): Fast EMA period
            slow (int): Slow EMA period
            signal (int): Signal line period
            
        Returns:
            pd.DataFrame: Data with MACD features
        """
        # Find the closing price column
        close_col = None
        for col in data.columns:
            if 'close' in col.lower():
                close_col = col
                break
        
        if close_col is None:
            print("Error: No close price column found")
            return data
        
        ema_fast = data[close_col].ewm(span=fast).mean()
        ema_slow = data[close_col].ewm(span=slow).mean()
        
        data['MACD'] = ema_fast - ema_slow
        data['MACD_Signal'] = data['MACD'].ewm(span=signal).mean()
        data['MACD_Diff'] = data['MACD'] - data['MACD_Signal']
        
        self.features_list.extend(['MACD', 'MACD_Signal', 'MACD_Diff'])
        return data
    
    def add_price_change_features(self, data):
        """
        Add price change features
        
        Args:
            data (pd.DataFrame): Input data
            
        Returns:
            pd.DataFrame: Data with price change features
        """
        # Find the closing price column
        close_col = None
        for col in data.columns:
            if 'close' in col.lower():
                close_col = col
                break
        
        if close_col is None:
            print("Error: No close price column found")
            return data
        
        data['Price_Change'] = data[close_col].pct_change() * 100
        data['Price_Change_5d'] = data[close_col].pct_change(periods=5) * 100
        data['Price_Change_10d'] = data[close_col].pct_change(periods=10) * 100
        
        self.features_list.extend(['Price_Change', 'Price_Change_5d', 'Price_Change_10d'])
        return data
    
    def add_volume_features(self, data):
        """
        Add volume-based features
        
        Args:
            data (pd.DataFrame): Input data with volume column
            
        Returns:
            pd.DataFrame: Data with volume features
        """
        # Find the volume column
        volume_col = None
        for col in data.columns:
            if 'volume' in col.lower():
                volume_col = col
                break
        
        if volume_col is None:
            print("Warning: No volume column found, skipping volume features")
            return data
        
        data['Volume_MA'] = data[volume_col].rolling(window=20).mean()
        data['Volume_Ratio'] = data[volume_col] / data['Volume_MA']
        
        self.features_list.extend(['Volume_MA', 'Volume_Ratio'])
        return data
    
    def engineer_features(self, data):
        """
        Apply all feature engineering steps
        
        Args:
            data (pd.DataFrame): Raw data
            
        Returns:
            pd.DataFrame: Data with engineered features
        """
        print("Engineering features...")
        
        # Add basic features
        self.add_moving_averages(data)
        self.add_volatility(data)
        self.add_rsi(data)
        self.add_macd(data)
        self.add_price_change_features(data)
        self.add_volume_features(data)
        
        return data
    
    def prepare_for_training(self, data, test_size=0.2):
        """
        Prepare data for model training
        
        Args:
            data (pd.DataFrame): Engineered features data
            test_size (float): Test set proportion
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        if data is None or len(data) == 0:
            raise ValueError("No data provided")
        
        # Drop rows with NaN values
        data = data.dropna()
        
        if len(data) < 50:
            raise ValueError(f"Insufficient data: {len(data)} samples (need at least 50)")
        
        # Separate features and target
        X = data[self.features_list]
        y = data['Target']
        
        # Check for NaN in features
        if X.isna().any().any():
            X = X.fillna(X.mean())
        
        if len(X) < 50:
            raise ValueError(f"Insufficient valid features: {len(X)} samples after cleaning")
        
        # Split into train and test
        split_idx = int(len(data) * (1 - test_size))
        
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        print(f"Features: {len(self.features_list)}")
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.values
    
    def get_feature_names(self):
        """Get list of feature names"""
        return self.features_list
