"""Database module for storing user predictions"""

import sqlite3
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import json
import uuid
import hashlib
import tempfile


class PredictionDatabase:
    """Manages user predictions in SQLite database with multi-user support"""
    
    def __init__(self, db_path="data/predictions.db"):
        """Initialize database"""
        # Try to use the specified path first
        try:
            os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
            # Test write access
            test_conn = sqlite3.connect(db_path)
            test_conn.execute("PRAGMA journal_mode=WAL")
            test_conn.close()
            self.db_path = db_path
        except (OSError, sqlite3.OperationalError):
            # Fall back to temp directory if data directory is not writable
            temp_dir = tempfile.gettempdir()
            self.db_path = os.path.join(temp_dir, "predictions.db")
            print(f"[PredictionDatabase] Warning: Could not write to {db_path}, using {self.db_path}")
        
        print(f"[PredictionDatabase] Initializing with db_path: {self.db_path}")
        self.init_database()
    
    def init_database(self):
        """Create tables if they don't exist"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.execute("PRAGMA journal_mode=WAL")  # Enable WAL mode for better concurrency
            cursor = conn.cursor()
            
            # Users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    invite_code TEXT UNIQUE,
                    is_admin INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            ''')
            
            # Check if is_admin column exists, add if not
            cursor.execute("PRAGMA table_info(users)")
            user_columns = [col[1] for col in cursor.fetchall()]
            if 'is_admin' not in user_columns:
                try:
                    cursor.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER DEFAULT 0")
                except sqlite3.OperationalError:
                    pass
            
            # Check if user_predictions table exists and has user_id column
            cursor.execute("PRAGMA table_info(user_predictions)")
            columns = cursor.fetchall()
            column_names = [col[1] for col in columns]
            
            if 'user_predictions' not in self._get_table_names(cursor):
                # Create new table if it doesn't exist
                cursor.execute('''
                    CREATE TABLE user_predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        market_date TEXT NOT NULL,
                        user_prediction TEXT NOT NULL,
                        predicted_change REAL,
                        notes TEXT,
                        actual_result TEXT,
                        is_correct INTEGER,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (user_id) REFERENCES users(id)
                    )
                ''')
            elif 'user_id' not in column_names:
                # Migrate old schema to new schema
                print("[PredictionDatabase] Migrating old schema to new schema...")
                cursor.execute("DROP TABLE IF EXISTS user_predictions_old")
                cursor.execute("ALTER TABLE user_predictions RENAME TO user_predictions_old")
                cursor.execute('''
                    CREATE TABLE user_predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        market_date TEXT NOT NULL,
                        user_prediction TEXT NOT NULL,
                        predicted_change REAL,
                        notes TEXT,
                        actual_result TEXT,
                        is_correct INTEGER,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (user_id) REFERENCES users(id)
                    )
                ''')
                # Assign all old predictions to a default user (ID 1) or first user
                cursor.execute("SELECT COUNT(*) FROM users")
                if cursor.fetchone()[0] > 0:
                    cursor.execute('''
                        INSERT INTO user_predictions 
                        (user_id, market_date, user_prediction, predicted_change, notes, actual_result, is_correct, created_at)
                        SELECT 1, market_date, user_prediction, confidence, notes, actual_result, is_correct, created_at
                        FROM user_predictions_old
                    ''')
                cursor.execute("DROP TABLE user_predictions_old")
                print("[PredictionDatabase] Schema migration complete")
            
            # Invite codes table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS invite_codes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT UNIQUE NOT NULL,
                    created_by_user_id INTEGER NOT NULL,
                    max_uses INTEGER,
                    current_uses INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (created_by_user_id) REFERENCES users(id)
                )
            ''')
            
            # Check if confidence column exists and needs to be renamed to predicted_change
            cursor.execute("PRAGMA table_info(user_predictions)")
            pred_columns = [col[1] for col in cursor.fetchall()]
            
            if 'confidence' in pred_columns and 'predicted_change' not in pred_columns:
                print("[PredictionDatabase] Migrating 'confidence' column to 'predicted_change'...")
                try:
                    cursor.execute("ALTER TABLE user_predictions RENAME COLUMN confidence TO predicted_change")
                    print("[PredictionDatabase] Column migration complete")
                except sqlite3.OperationalError:
                    # Fallback for older SQLite versions
                    print("[PredictionDatabase] SQLite version doesn't support RENAME COLUMN, using table recreation...")
                    cursor.execute("ALTER TABLE user_predictions RENAME TO user_predictions_temp")
                    cursor.execute('''
                        CREATE TABLE user_predictions (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id INTEGER NOT NULL,
                            market_date TEXT NOT NULL,
                            user_prediction TEXT NOT NULL,
                            predicted_change REAL,
                            notes TEXT,
                            actual_result TEXT,
                            is_correct INTEGER,
                            created_at TEXT NOT NULL,
                            FOREIGN KEY (user_id) REFERENCES users(id)
                        )
                    ''')
                    cursor.execute('''
                        INSERT INTO user_predictions 
                        SELECT id, user_id, market_date, user_prediction, confidence, notes, actual_result, is_correct, created_at
                        FROM user_predictions_temp
                    ''')
                    cursor.execute("DROP TABLE user_predictions_temp")
            
            # Market results table to store daily UP/DOWN results
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS market_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    market_date TEXT UNIQUE NOT NULL,
                    actual_result TEXT NOT NULL,
                    open_price REAL,
                    close_price REAL,
                    created_at TEXT NOT NULL
                )
            ''')
            
            conn.commit()
            conn.close()
            print(f"[PredictionDatabase] Database tables initialized at {self.db_path}")
        except Exception as e:
            print(f"[PredictionDatabase] Error initializing database: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def _get_table_names(self, cursor):
        """Get list of table names"""
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        return [row[0] for row in cursor.fetchall()]
    
    def hash_password(self, password):
        """Hash password"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def create_user(self, username, password):
        """Create new user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            password_hash = self.hash_password(password)
            created_at = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
            
            cursor.execute('''
                INSERT INTO users (username, password_hash, created_at)
                VALUES (?, ?, ?)
            ''', (username, password_hash, created_at))
            
            conn.commit()
            user_id = cursor.lastrowid
            return user_id
        except sqlite3.IntegrityError:
            return None
        finally:
            if conn:
                conn.close()
    
    def verify_user(self, username, password):
        """Verify user credentials"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        password_hash = self.hash_password(password)
        cursor.execute('SELECT id FROM users WHERE username = ? AND password_hash = ?', 
                      (username, password_hash))
        result = cursor.fetchone()
        conn.close()
        
        return result[0] if result else None
    
    def get_user_by_username(self, username):
        """Get user ID by username"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
        result = cursor.fetchone()
        conn.close()
        
        return result[0] if result else None
    
    def generate_invite_code(self, user_id, max_uses=None):
        """Generate shareable invite code"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        code = str(uuid.uuid4())[:8].upper()
        created_at = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
        
        cursor.execute('''
            INSERT INTO invite_codes (code, created_by_user_id, max_uses, created_at)
            VALUES (?, ?, ?, ?)
        ''', (code, user_id, max_uses, created_at))
        
        conn.commit()
        conn.close()
        return code
    
    def validate_invite_code(self, code):
        """Check if invite code is valid"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, max_uses, current_uses FROM invite_codes WHERE code = ?
        ''', (code,))
        result = cursor.fetchone()
        
        if result:
            code_id, max_uses, current_uses = result
            if max_uses is None or current_uses < max_uses:
                conn.close()
                return True
        
        conn.close()
        return False
    
    def use_invite_code(self, code):
        """Increment invite code usage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE invite_codes SET current_uses = current_uses + 1 WHERE code = ?
        ''', (code,))
        
        conn.commit()
        conn.close()
    
    def add_prediction(self, user_id, market_date, user_prediction, predicted_change=0.0, notes=""):
        """Add a new user prediction
        
        Args:
            user_id: User ID
            market_date: Market date (YYYY-MM-DD)
            user_prediction: "UP" or "DOWN"
            predicted_change: Predicted percentage change (e.g., 0.05 for +0.05%, -0.02 for -0.02%)
            notes: Optional notes
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        created_at = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
        
        cursor.execute('''
            INSERT INTO user_predictions 
            (user_id, market_date, user_prediction, predicted_change, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, market_date, user_prediction.upper(), predicted_change, notes, created_at))
        
        conn.commit()
        pred_id = cursor.lastrowid
        conn.close()
        
        return pred_id
    
    def update_result(self, prediction_id, actual_result, is_correct):
        """Update prediction with actual market result"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE user_predictions
            SET actual_result = ?, is_correct = ?
            WHERE id = ?
        ''', (actual_result.upper(), 1 if is_correct else 0, prediction_id))
        
        conn.commit()
        conn.close()
    
    def update_prediction(self, prediction_id, user_prediction, predicted_change, notes=""):
        """Update user prediction before market close"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE user_predictions
                SET user_prediction = ?, predicted_change = ?, notes = ?
                WHERE id = ?
            ''', (user_prediction.upper(), predicted_change, notes, prediction_id))
            
            conn.commit()
            conn.close()
            print(f"[PredictionDatabase] Updated prediction {prediction_id}")
            return True
        except Exception as e:
            print(f"[PredictionDatabase] Error updating prediction: {str(e)}")
            return False
    
    def get_user_predictions(self, user_id):
        """Get all predictions for a user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM user_predictions 
                WHERE user_id = ? 
                ORDER BY market_date DESC
            ''', (user_id,))
            results = cursor.fetchall()
            conn.close()
            
            return results
        except sqlite3.OperationalError as e:
            print(f"[PredictionDatabase] SQLite error in get_user_predictions: {str(e)}")
            return []
        except Exception as e:
            print(f"[PredictionDatabase] Unexpected error in get_user_predictions: {str(e)}")
            return []
    
    def get_prediction_by_market_date(self, user_id, market_date):
        """Get prediction for a specific market date"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM user_predictions 
                WHERE user_id = ? AND market_date = ?
            ''', (user_id, market_date))
            result = cursor.fetchone()
            conn.close()
            
            return result
        except sqlite3.OperationalError as e:
            print(f"[PredictionDatabase] SQLite error in get_prediction_by_market_date: {str(e)}")
            return None
        except Exception as e:
            print(f"[PredictionDatabase] Unexpected error in get_prediction_by_market_date: {str(e)}")
            return None
    
    def get_user_streak(self, user_id):
        """Calculate current streak for user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT is_correct FROM user_predictions 
                WHERE user_id = ? AND is_correct IS NOT NULL
                ORDER BY market_date DESC
            ''', (user_id,))
            
            results = cursor.fetchall()
            conn.close()
            
            streak = 0
            for result in results:
                if result[0] == 1:
                    streak += 1
                else:
                    break
            
            return streak
        except sqlite3.OperationalError as e:
            print(f"[PredictionDatabase] SQLite error in get_user_streak: {str(e)}")
            return 0
        except Exception as e:
            print(f"[PredictionDatabase] Unexpected error in get_user_streak: {str(e)}")
            return 0
    
    def get_user_stats(self, user_id):
        """Get prediction statistics for user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Total predictions (completed)
            cursor.execute('''
                SELECT COUNT(*) FROM user_predictions 
                WHERE user_id = ? AND is_correct IS NOT NULL
            ''', (user_id,))
            total = cursor.fetchone()[0]
            
            # Correct predictions
            cursor.execute('''
                SELECT COUNT(*) FROM user_predictions 
                WHERE user_id = ? AND is_correct = 1
            ''', (user_id,))
            correct = cursor.fetchone()[0]
            
            # Incorrect predictions
            cursor.execute('''
                SELECT COUNT(*) FROM user_predictions 
                WHERE user_id = ? AND is_correct = 0
            ''', (user_id,))
            incorrect = cursor.fetchone()[0]
            
            conn.close()
            
            accuracy = (correct / total * 100) if total > 0 else 0
            
            return {
                'total': total,
                'correct': correct,
                'incorrect': incorrect,
                'accuracy': accuracy,
                'streak': self.get_user_streak(user_id)
            }
        except sqlite3.OperationalError as e:
            print(f"[PredictionDatabase] SQLite error in get_user_stats: {str(e)}")
            print(f"[PredictionDatabase] Database path: {self.db_path}")
            print(f"[PredictionDatabase] User ID: {user_id}")
            # Return default stats if database error occurs
            return {
                'total': 0,
                'correct': 0,
                'incorrect': 0,
                'accuracy': 0,
                'streak': 0
            }
        except Exception as e:
            print(f"[PredictionDatabase] Unexpected error in get_user_stats: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def db_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)
    
    def get_all_predictions(self):
        """Get all predictions from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT 
                    id, user_id, market_date, user_prediction, confidence, 
                    notes, actual_result, is_correct, created_at
                FROM user_predictions
                ORDER BY market_date DESC
            ''')
            
            results = cursor.fetchall()
            conn.close()
            return results
        except Exception as e:
            print(f"Error getting all predictions: {e}")
            return []
    
    def get_leaderboard(self):
        """Get leaderboard of all users"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT 
                    u.id, u.username,
                    COUNT(CASE WHEN up.is_correct = 1 THEN 1 END) as correct,
                    COUNT(CASE WHEN up.is_correct IS NOT NULL THEN 1 END) as total
                FROM users u
                LEFT JOIN user_predictions up ON u.id = up.user_id
                GROUP BY u.id, u.username
                ORDER BY correct DESC, total DESC
            ''')
            
            results = cursor.fetchall()
            conn.close()
            
            leaderboard = []
            for user_id, username, correct, total in results:
                accuracy = (correct / total * 100) if total > 0 else 0
                streak = self.get_user_streak(user_id)
                leaderboard.append({
                    'username': username,
                    'correct': correct,
                    'total': total,
                    'accuracy': accuracy,
                    'streak': streak
                })
            
            return leaderboard
        except sqlite3.OperationalError as e:
            print(f"[PredictionDatabase] SQLite error in get_leaderboard: {str(e)}")
            return []
        except Exception as e:
            print(f"[PredictionDatabase] Unexpected error in get_leaderboard: {str(e)}")
            return []
    
    def is_admin(self, user_id):
        """Check if user is admin"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT is_admin FROM users WHERE id = ?', (user_id,))
            result = cursor.fetchone()
            conn.close()
            
            return result[0] == 1 if result else False
        except Exception as e:
            print(f"[PredictionDatabase] Error checking admin status: {str(e)}")
            return False
    
    def set_admin(self, user_id, is_admin=True):
        """Set user as admin"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('UPDATE users SET is_admin = ? WHERE id = ?', (1 if is_admin else 0, user_id))
            conn.commit()
            print(f"[PredictionDatabase] User {user_id} admin status set to {is_admin}")
        except Exception as e:
            print(f"[PredictionDatabase] Error setting admin: {str(e)}")
        finally:
            if conn:
                conn.close()
    
    def reset_user_password(self, user_id, new_password):
        """Reset a user's password (admin function)"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            password_hash = self.hash_password(new_password)
            cursor.execute('UPDATE users SET password_hash = ? WHERE id = ?', (password_hash, user_id))
            conn.commit()
            return True
        except Exception as e:
            print(f"[PredictionDatabase] Error resetting password: {str(e)}")
            return False
        finally:
            if conn:
                conn.close()
    
    def reset_password_by_username(self, username, new_password):
        """Reset a user's password by username (public password reset)"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            password_hash = self.hash_password(new_password)
            cursor.execute('UPDATE users SET password_hash = ? WHERE username = ?', (password_hash, username))
            conn.commit()
            
            if cursor.rowcount > 0:
                conn.close()
                return True
            else:
                conn.close()
                return False
        except Exception as e:
            print(f"[PredictionDatabase] Error resetting password: {str(e)}")
            return False
    
    def get_all_users_with_predictions(self):
        """Get all users and their predictions for admin view"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT 
                    u.id, u.username,
                    COUNT(CASE WHEN up.is_correct IS NOT NULL THEN 1 END) as total_predictions,
                    COUNT(CASE WHEN up.is_correct = 1 THEN 1 END) as correct,
                    u.created_at
                FROM users u
                LEFT JOIN user_predictions up ON u.id = up.user_id
                GROUP BY u.id, u.username, u.created_at
                ORDER BY u.created_at DESC
            ''')
            
            results = cursor.fetchall()
            conn.close()
            
            users = []
            for user_id, username, total, correct, created_at in results:
                users.append({
                    'user_id': user_id,
                    'username': username,
                    'total_predictions': total,
                    'correct': correct,
                    'accuracy': (correct / total * 100) if total > 0 else 0,
                    'created_at': created_at
                })
            
            return users
        except Exception as e:
            print(f"[PredictionDatabase] Error getting all users: {str(e)}")
            return []
    
    def delete_user(self, user_id):
        """Delete a user and all their predictions (admin function)"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Delete user's predictions first
            cursor.execute('DELETE FROM user_predictions WHERE user_id = ?', (user_id,))
            
            # Delete user's invite codes
            cursor.execute('DELETE FROM invite_codes WHERE created_by_user_id = ?', (user_id,))
            
            # Delete user
            cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
            
            conn.commit()
            return True
        except Exception as e:
            print(f"[PredictionDatabase] Error deleting user: {str(e)}")
            return False
        finally:
            if conn:
                conn.close()
    
    def delete_prediction(self, prediction_id):
        """Delete a specific prediction"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('DELETE FROM user_predictions WHERE id = ?', (prediction_id,))
            conn.commit()
            conn.close()
            print(f"[PredictionDatabase] Deleted prediction {prediction_id}")
            return True
        except Exception as e:
            print(f"[PredictionDatabase] Error deleting prediction: {str(e)}")
            return False
    
    def get_user_predictions_admin(self, user_id):
        """Get all predictions for a user (admin view with IDs)"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT id, market_date, user_prediction, confidence, actual_result, is_correct, created_at
                FROM user_predictions 
                WHERE user_id = ? 
                ORDER BY market_date DESC
            ''', (user_id,))
            results = cursor.fetchall()
            
            return results
        except Exception as e:
            print(f"[PredictionDatabase] Error getting user predictions: {str(e)}")
            return []
        finally:
            if conn:
                conn.close()
    
    def ensure_ai_user(self):
        """Ensure AI user exists in database, create if not"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('SELECT id FROM users WHERE username = ?', ('🤖 AI Predictor',))
            result = cursor.fetchone()
            
            if result:
                return result[0]
            else:
                # Create AI user
                created_at = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
                cursor.execute('''
                    INSERT INTO users (username, password_hash, created_at)
                    VALUES (?, ?, ?)
                ''', ('🤖 AI Predictor', 'ai_predictor_no_password', created_at))
                conn.commit()
                ai_user_id = cursor.lastrowid
                return ai_user_id
        except Exception as e:
            print(f"[PredictionDatabase] Error ensuring AI user: {str(e)}")
            return None
        finally:
            conn.close()
    
    def add_ai_prediction(self, market_date, prediction, predicted_change=0.0):
        """Add AI prediction to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Get or create AI user
            ai_user_id = self.ensure_ai_user()
            
            # Check if AI already has prediction for this date
            cursor.execute('''
                SELECT id FROM user_predictions 
                WHERE user_id = ? AND market_date = ?
            ''', (ai_user_id, market_date))
            
            if cursor.fetchone():
                # Already predicted for this date
                return False
            
            created_at = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
            
            cursor.execute('''
                INSERT INTO user_predictions (user_id, market_date, user_prediction, predicted_change, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (ai_user_id, market_date, prediction, predicted_change, 'AI Model Prediction', created_at))
            
            conn.commit()
            return True
        except Exception as e:
            print(f"[PredictionDatabase] Error adding AI prediction: {str(e)}")
            return False
        finally:
            conn.close()
    
    def get_ai_user_id(self):
        """Get AI user ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('SELECT id FROM users WHERE username = ?', ('🤖 AI Predictor',))
            result = cursor.fetchone()
            return result[0] if result else None
        finally:
            conn.close()
    
    def store_market_result(self, market_date, actual_result, open_price=None, close_price=None):
        """Store the actual market result for a date (UP or DOWN)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            created_at = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
            
            cursor.execute('''
                INSERT OR REPLACE INTO market_results (market_date, actual_result, open_price, close_price, created_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (market_date, actual_result, open_price, close_price, created_at))
            
            conn.commit()
            return True
        except Exception as e:
            print(f"[PredictionDatabase] Error storing market result: {str(e)}")
            return False
        finally:
            conn.close()
    
    def get_market_result(self, market_date):
        """Get the actual market result for a date"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('SELECT actual_result FROM market_results WHERE market_date = ?', (market_date,))
            result = cursor.fetchone()
            return result[0] if result else None
        finally:
            conn.close()

