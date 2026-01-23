"""Database module for storing user predictions"""

import sqlite3
import os
from datetime import datetime
import json


class PredictionDatabase:
    """Manages user predictions in SQLite database"""
    
    def __init__(self, db_path="data/predictions.db"):
        """Initialize database"""
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Create tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_date TEXT NOT NULL,
                market_date TEXT NOT NULL,
                user_prediction TEXT NOT NULL,
                confidence INTEGER,
                notes TEXT,
                actual_result TEXT,
                is_correct INTEGER,
                created_at TEXT NOT NULL
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_prediction(self, market_date, user_prediction, confidence=50, notes=""):
        """
        Add a new user prediction
        
        Args:
            market_date (str): Date of market prediction (YYYY-MM-DD)
            user_prediction (str): "UP" or "DOWN"
            confidence (int): User's confidence 0-100
            notes (str): Optional notes
            
        Returns:
            int: Prediction ID
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        prediction_date = datetime.now().strftime("%Y-%m-%d")
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        cursor.execute('''
            INSERT INTO user_predictions 
            (prediction_date, market_date, user_prediction, confidence, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (prediction_date, market_date, user_prediction.upper(), confidence, notes, created_at))
        
        conn.commit()
        pred_id = cursor.lastrowid
        conn.close()
        
        return pred_id
    
    def update_result(self, prediction_id, actual_result, is_correct):
        """
        Update prediction with actual market result
        
        Args:
            prediction_id (int): ID of prediction
            actual_result (str): "UP" or "DOWN"
            is_correct (bool): Whether prediction was correct
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE user_predictions
            SET actual_result = ?, is_correct = ?
            WHERE id = ?
        ''', (actual_result.upper(), 1 if is_correct else 0, prediction_id))
        
        conn.commit()
        conn.close()
    
    def get_all_predictions(self):
        """Get all predictions"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM user_predictions ORDER BY market_date DESC')
        results = cursor.fetchall()
        conn.close()
        
        return results
    
    def get_predictions_by_date(self, prediction_date):
        """Get predictions made on a specific date"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT * FROM user_predictions WHERE prediction_date = ? ORDER BY created_at DESC',
            (prediction_date,)
        )
        results = cursor.fetchall()
        conn.close()
        
        return results
    
    def get_prediction_by_market_date(self, market_date):
        """Get prediction for a specific market date"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT * FROM user_predictions WHERE market_date = ?',
            (market_date,)
        )
        result = cursor.fetchone()
        conn.close()
        
        return result
    
    def get_streak(self):
        """
        Calculate current streak
        
        Returns:
            int: Current winning streak (only counts completed predictions)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get only completed predictions (where result is determined)
        cursor.execute('''
            SELECT is_correct FROM user_predictions 
            WHERE is_correct IS NOT NULL 
            ORDER BY market_date DESC
        ''')
        
        results = cursor.fetchall()
        conn.close()
        
        streak = 0
        for result in results:
            if result[0] == 1:  # Correct
                streak += 1
            else:
                break
        
        return streak
    
    def get_stats(self):
        """
        Get prediction statistics
        
        Returns:
            dict: Stats including total, correct, incorrect, accuracy
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Total predictions (completed)
        cursor.execute('SELECT COUNT(*) FROM user_predictions WHERE is_correct IS NOT NULL')
        total = cursor.fetchone()[0]
        
        # Correct predictions
        cursor.execute('SELECT COUNT(*) FROM user_predictions WHERE is_correct = 1')
        correct = cursor.fetchone()[0]
        
        # Incorrect predictions
        cursor.execute('SELECT COUNT(*) FROM user_predictions WHERE is_correct = 0')
        incorrect = cursor.fetchone()[0]
        
        conn.close()
        
        accuracy = (correct / total * 100) if total > 0 else 0
        
        return {
            'total': total,
            'correct': correct,
            'incorrect': incorrect,
            'accuracy': accuracy,
            'streak': self.get_streak()
        }
    
    def get_column_names(self):
        """Get column names for predictions table"""
        return [
            'id', 'prediction_date', 'market_date', 'user_prediction',
            'confidence', 'notes', 'actual_result', 'is_correct', 'created_at'
        ]
