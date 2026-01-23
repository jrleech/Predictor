"""Module for fetching S&P 500 historical data"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import os


class DataFetcher:
    """Fetches and manages S&P 500 historical data"""
    
    def __init__(self, symbol="^GSPC", data_dir="data"):
        """
        Initialize DataFetcher
        
        Args:
            symbol (str): S&P 500 ticker symbol
            data_dir (str): Directory to store data
        """
        self.symbol = symbol
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.data = None
    
    def fetch_data(self, start_date=None, end_date=None, days_back=500):
        """
        Fetch historical data for S&P 500
        
        Args:
            start_date (str): Start date in format 'YYYY-MM-DD'
            end_date (str): End date in format 'YYYY-MM-DD'
            days_back (int): If start_date not specified, fetch last N days
            
        Returns:
            pd.DataFrame: Historical data with OHLCV
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        
        print(f"Fetching {self.symbol} data from {start_date} to {end_date}...")
        
        try:
            self.data = yf.download(self.symbol, start=start_date, end=end_date)
            
            if self.data is None or len(self.data) == 0:
                print("No data returned from yfinance")
                return None
            
            self.data = self.data.reset_index()
            # Flatten column names if they are MultiIndex
            if isinstance(self.data.columns, pd.MultiIndex):
                self.data.columns = ['_'.join(col).strip('_') for col in self.data.columns.values]
            
            print(f"Successfully fetched {len(self.data)} records")
            print(f"Columns: {list(self.data.columns)}")
            return self.data
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def add_daily_return(self):
        """Calculate daily returns and add to dataframe"""
        if self.data is None:
            return None
        
        # Find the closing price column (handles various naming conventions)
        close_col = None
        for col in self.data.columns:
            if 'close' in col.lower():
                close_col = col
                break
        
        if close_col is None:
            print("Error: No close price column found")
            return None
        
        self.data['Daily_Return'] = self.data[close_col].pct_change() * 100
        return self.data
    
    def add_target_label(self, threshold=0.01):
        """
        Create target label (1 for green day, 0 for red day)
        
        Args:
            threshold (float): Percentage threshold (default 0.01% for green)
            
        Returns:
            pd.DataFrame: Data with target column
        """
        if self.data is None or 'Daily_Return' not in self.data.columns:
            self.add_daily_return()
        
        self.data['Target'] = (self.data['Daily_Return'] > threshold).astype(int)
        return self.data
    
    def save_data(self, filename=None):
        """Save fetched data to CSV"""
        if self.data is None:
            print("No data to save")
            return
        
        if filename is None:
            filename = f"{self.symbol}_data.csv"
        
        filepath = os.path.join(self.data_dir, filename)
        self.data.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
    
    def load_data(self, filename=None):
        """Load data from CSV"""
        if filename is None:
            filename = f"{self.symbol}_data.csv"
        
        filepath = os.path.join(self.data_dir, filename)
        if os.path.exists(filepath):
            self.data = pd.read_csv(filepath)
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            print(f"Data loaded from {filepath}")
            return self.data
        else:
            print(f"File not found: {filepath}")
            return None
    
    def get_data(self):
        """Get current data"""
        return self.data
