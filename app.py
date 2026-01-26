"""Streamlit web app for S&P 500 predictions with user accounts - v2.0"""

import streamlit as st
import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import yfinance as yf
import threading
import time
import warnings
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from prediction_database import PredictionDatabase
from data_fetcher import DataFetcher
from feature_engineer import FeatureEngineer
from predictor import Predictor

warnings.filterwarnings('ignore')

# Market holidays for 2025-2026
MARKET_HOLIDAYS = {
    # 2025
    '2025-01-20',  # MLK Day
    '2025-02-17',  # Presidents Day
    '2025-03-17',  # St. Patrick's Day (observed by some markets)
    '2025-04-18',  # Good Friday
    '2025-05-26',  # Memorial Day
    '2025-06-19',  # Juneteenth
    '2025-07-04',  # Independence Day
    '2025-09-01',  # Labor Day
    '2025-11-27',  # Thanksgiving
    '2025-11-28',  # Day after Thanksgiving
    '2025-12-25',  # Christmas
    # 2026
    '2026-01-19',  # MLK Day
    '2026-02-16',  # Presidents Day
    '2026-03-17',  # St. Patrick's Day (observed)
    '2026-04-03',  # Good Friday
    '2026-05-25',  # Memorial Day
    '2026-06-19',  # Juneteenth
    '2026-07-03',  # Independence Day (observed)
    '2026-09-07',  # Labor Day
    '2026-11-26',  # Thanksgiving
    '2026-11-27',  # Day after Thanksgiving
    '2026-12-25',  # Christmas
}

def get_next_market_trading_day(start_date=None):
    """Get the next market trading day (skip weekends and holidays)"""
    if start_date is None:
        start_date = datetime.now(ZoneInfo("America/Chicago"))
    
    next_day = start_date + timedelta(days=1)
    
    while True:
        day_str = next_day.strftime("%Y-%m-%d")
        # Check if weekend (5=Saturday, 6=Sunday)
        is_weekend = next_day.weekday() >= 5
        # Check if market holiday
        is_holiday = day_str in MARKET_HOLIDAYS
        
        if not is_weekend and not is_holiday:
            return day_str, next_day
        
        next_day += timedelta(days=1)

def get_sp500_realtime():
    """Get real-time S&P 500 data"""
    try:
        sp500 = yf.Ticker("^GSPC")
        data = sp500.history(period="1d")
        
        if len(data) == 0:
            return None
        
        latest = data.iloc[-1]
        today_open = latest['Open']
        current_price = latest['Close']
        
        # Calculate change
        change = current_price - today_open
        change_pct = (change / today_open) * 100
        
        return {
            'price': current_price,
            'open': today_open,
            'change': change,
            'change_pct': change_pct,
            'is_up': change >= 0
        }
    except Exception as e:
        print(f"Error fetching S&P 500 data: {e}")
        return None

def auto_verify_predictions(db):
    """Auto-verify predictions at 3 PM"""
    while True:
        now = datetime.now(ZoneInfo("America/Chicago"))
        
        # Check if it's 3 PM (market close)
        if now.hour == 15 and now.minute == 0:
            try:
                # Get today's date
                today_str = now.strftime("%Y-%m-%d")
                
                # Check if today is a market day
                is_weekend = now.weekday() >= 5
                is_holiday = today_str in MARKET_HOLIDAYS
                
                if not is_weekend and not is_holiday:
                    # Get S&P 500 data for today
                    sp500 = yf.Ticker("^GSPC")
                    data = sp500.history(period="1d")
                    
                    if len(data) > 0:
                        latest = data.iloc[-1]
                        today_open = latest['Open']
                        today_close = latest['Close']
                        
                        # Determine if market was UP or DOWN
                        actual_result = "UP" if today_close >= today_open else "DOWN"
                        
                        # Store the market result for today
                        db.store_market_result(today_str, actual_result, today_open, today_close)
                        print(f"[Auto-Verify] Stored market result for {today_str}: {actual_result}")
                        
                        # Get all pending predictions for today
                        all_predictions = db.get_all_predictions()
                        
                        for pred in all_predictions:
                            pred_id, user_id, market_date, user_pred, predicted_change, notes, actual, is_correct, created = pred
                            
                            # Check if this prediction is for today and hasn't been verified yet
                            if market_date == today_str and actual is None:
                                is_correct_result = (user_pred == actual_result)
                                db.update_result(pred_id, actual_result, is_correct_result)
                                print(f"[Auto-Verify] Updated prediction {pred_id}: {user_pred} vs {actual_result} - {'CORRECT' if is_correct_result else 'INCORRECT'}")
                        
                        print(f"[Auto-Verify] Completed verification for {today_str}")
            except Exception as e:
                print(f"[Auto-Verify] Error: {e}")
            
            # Wait until next hour to avoid running multiple times
            time.sleep(3600)
        else:
            # Check again in 30 seconds
            time.sleep(30)

@st.cache_resource
def get_ai_prediction(market_date_str):
    """Get AI prediction for a specific market date with predicted percentage change"""
    try:
        import random
        
        # Try to use ML models if available
        try:
            if os.path.exists("models/random_forest.pkl") and os.path.exists("models/svm.pkl"):
                print("[AI Prediction] Attempting ML model prediction...")
                
                rf_model = joblib.load("models/random_forest.pkl")
                svm_model = joblib.load("models/svm.pkl")
                
                fetcher = DataFetcher()
                historical_data = fetcher.fetch_data(days=500)
                
                if historical_data is not None and len(historical_data) > 0:
                    engineer = FeatureEngineer()
                    features_df = engineer.engineer_features(historical_data)
                    
                    if features_df is not None and len(features_df) > 0:
                        scaler = joblib.load("models/scaler.pkl") if os.path.exists("models/scaler.pkl") else None
                        X_latest = features_df.iloc[-1:].values
                        
                        if scaler:
                            X_latest = scaler.transform(X_latest)
                        
                        predictor = Predictor(rf_model=rf_model, svm_model=svm_model, scaler=scaler)
                        result = predictor.ensemble_prediction(X_latest)
                        
                        if result:
                            prediction = "UP" if result['ensemble_prediction'] == 1 else "DOWN"
                            # Generate predicted change based on confidence (0.05% to 1.5%)
                            confidence = result['ensemble_confidence']
                            predicted_change = confidence * 1.5  # Scale to range
                            if prediction == "DOWN":
                                predicted_change = -predicted_change
                            print(f"[AI Prediction] ML Prediction: {prediction} ({predicted_change:.2f}%)")
                            return prediction, predicted_change
        except Exception as e:
            print(f"[AI Prediction] ML model failed, using fallback: {str(e)}")
        
        # Fallback: Use simple momentum indicator
        print("[AI Prediction] Using momentum-based fallback prediction...")
        try:
            sp500 = yf.Ticker("^GSPC")
            data = sp500.history(period="60d")
            
            if len(data) > 0:
                # Calculate simple momentum: compare last close to 20-day average
                recent_close = data['Close'].iloc[-1]
                ma_20 = data['Close'].tail(20).mean()
                
                # Use momentum plus some randomness for variety
                momentum_signal = "UP" if recent_close > ma_20 else "DOWN"
                
                # Generate predicted change (-0.5% to +0.8%)
                predicted_change = random.uniform(0.1, 0.8)
                if momentum_signal == "DOWN":
                    predicted_change = -predicted_change
                
                print(f"[AI Prediction] Fallback Prediction: {momentum_signal} ({predicted_change:.2f}%)")
                return momentum_signal, predicted_change
        except Exception as e:
            print(f"[AI Prediction] Fallback also failed: {str(e)}")
        
        # Last resort: random prediction
        print("[AI Prediction] Using random prediction as last resort")
        prediction = random.choice(["UP", "DOWN"])
        predicted_change = random.uniform(0.05, 0.5)
        if prediction == "DOWN":
            predicted_change = -predicted_change
        return prediction, predicted_change
        
    except Exception as e:
        print(f"[AI Prediction] Critical error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

# Add mobile-friendly CSS
st.markdown("""
<style>
    /* Mobile optimization */
    @media (max-width: 640px) {
        .stMetric {
            margin-bottom: 1rem;
        }
        .stButton > button {
            width: 100%;
            font-size: 1rem;
            padding: 0.75rem;
        }
        .stDataFrame {
            font-size: 0.9rem;
        }
        h1 { font-size: 1.5rem; }
        h2 { font-size: 1.2rem; }
    }
    
    /* General improvements */
    .stMetric {
        background-color: rgba(28, 131, 225, 0.1);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    
    body {
        max-width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Page configuration
st.set_page_config(
    page_title="S&P 500 Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize session state
if 'db' not in st.session_state:
    try:
        st.session_state.db = PredictionDatabase()
        print("[app.py] Database initialized successfully")
        
        # Ensure AI user exists
        st.session_state.db.ensure_ai_user()
        print("[app.py] AI user ensured")
    except Exception as e:
        st.error(f"❌ Database initialization error: {str(e)}")
        print(f"[app.py] Database init error: {str(e)}")
        import traceback
        traceback.print_exc()
        st.session_state.db = None

if 'verification_thread_started' not in st.session_state:
    if st.session_state.db is not None:
        try:
            verification_thread = threading.Thread(target=auto_verify_predictions, args=(st.session_state.db,), daemon=True)
            verification_thread.start()
            st.session_state.verification_thread_started = True
            print("[app.py] Auto-verification thread started")
        except Exception as e:
            print(f"[app.py] Error starting verification thread: {e}")
            st.session_state.verification_thread_started = False
    else:
        st.session_state.verification_thread_started = False

if 'user_id' not in st.session_state:
    st.session_state.user_id = None
    st.session_state.username = None

if 'predictor' not in st.session_state:
    st.session_state.predictor = None
    st.session_state.data = None
    st.session_state.feature_engineer = None


# Login/Register page
def show_login_page():
    """Show login and registration page"""
    if st.session_state.db is None:
        st.error("❌ Database initialization failed. Please refresh the page or contact support.")
        return
    
    st.title("📈 S&P 500 Market Predictor")
    st.write("AI-powered predictions • Multi-player competition • Track your streak")
    
    # Create tabs for Login, Register, and Password Reset
    tab1, tab2, tab3 = st.tabs(["🔐 Login", "✨ Register", "🔑 Reset Password"])
    
    with tab1:
        st.subheader("Login")
        login_username = st.text_input("Username", key="login_user")
        login_password = st.text_input("Password", type="password", key="login_pass")
        
        if st.button("Login", use_container_width=True):
            try:
                user_id = st.session_state.db.verify_user(login_username, login_password)
                if user_id:
                    st.session_state.user_id = user_id
                    st.session_state.username = login_username
                    st.success("✅ Logged in successfully!")
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password")
            except Exception as e:
                st.error(f"❌ Login error: {str(e)}")
    
    with tab2:
        st.subheader("Register")
        reg_username = st.text_input("Choose Username", key="reg_user")
        reg_password = st.text_input("Choose Password", type="password", key="reg_pass")
        invite_code = st.text_input("Invite Code (optional)", key="invite", help="Enter an invite code if you were invited to join")
        
        if st.button("Register", use_container_width=True):
            # Validate invite code if provided
            if invite_code:
                try:
                    if not st.session_state.db.validate_invite_code(invite_code):
                        st.error("❌ Invalid or expired invite code")
                        return
                except Exception as e:
                    st.error(f"❌ Invite code validation error: {str(e)}")
                    return
            
            if not reg_username or not reg_password:
                st.error("❌ Username and password required")
            elif len(reg_username) < 3:
                st.error("❌ Username must be at least 3 characters")
            else:
                try:
                    user_id = st.session_state.db.create_user(reg_username, reg_password)
                    if user_id:
                        if invite_code:
                            st.session_state.db.use_invite_code(invite_code)
                        st.session_state.user_id = user_id
                        st.session_state.username = reg_username
                        st.success("✅ Account created! Logging in...")
                        st.rerun()
                    else:
                        st.error("❌ Username already exists")
                except Exception as e:
                    st.error(f"❌ Registration error: {str(e)}")
    
    with tab3:
        st.subheader("Reset Your Password")
        reset_username = st.text_input("Enter your username", key="reset_user")
        reset_password = st.text_input("Enter new password", type="password", key="reset_pass")
        
        if st.button("Reset Password", use_container_width=True):
            if not reset_username or not reset_password:
                st.error("❌ Username and password required")
            elif len(reset_password) < 3:
                st.error("❌ Password must be at least 3 characters")
            else:
                try:
                    if st.session_state.db.reset_password_by_username(reset_username, reset_password):
                        st.success("✅ Password reset successfully! You can now login with your new password.")
                    else:
                        st.error("❌ Username not found")
                except Exception as e:
                    st.error(f"❌ Password reset error: {str(e)}")
    
    st.divider()
    st.info("🎯 **How it works**: Make daily predictions of S&P 500 movement (UP/DOWN), track your accuracy, and compete on the leaderboard!")



# Main app
def show_main_app():
    """Show main application"""
    st.title(f"📈 S&P 500 Market Predictor")
    
    # Real-time S&P 500 display
    sp500_data = get_sp500_realtime()
    
    if sp500_data:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if sp500_data['is_up']:
                st.markdown(f"""
                <div style='text-align: center; padding: 15px; background-color: #90EE90; border-radius: 10px;'>
                    <h3 style='color: green; margin: 0;'>🟢 UP</h3>
                    <p style='margin: 0; font-size: 14px;'>+{sp500_data['change_pct']:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style='text-align: center; padding: 15px; background-color: #FFB6C6; border-radius: 10px;'>
                    <h3 style='color: red; margin: 0;'>🔴 DOWN</h3>
                    <p style='margin: 0; font-size: 14px;'>{sp500_data['change_pct']:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.metric("Current Price", f"${sp500_data['price']:.2f}", f"{sp500_data['change_pct']:+.2f}%")
        
        with col3:
            st.metric("Today's Open", f"${sp500_data['open']:.2f}")
    
    st.write(f"Welcome, **{st.session_state.username}**!")
    
    # Sidebar with navigation and logout
    with st.sidebar:
        st.header(f"👤 {st.session_state.username}")
        
        # Build navigation options
        nav_options = ["Make Prediction", "My Predictions", "All Predictions", "Leaderboard", "Invite Friends", "Logout"]
        
        option = st.radio("Navigation", nav_options)
        
        if option == "Logout":
            st.session_state.user_id = None
            st.session_state.username = None
            st.success("Logged out!")
            st.rerun()
    
    # Get user stats
    stats = st.session_state.db.get_user_stats(st.session_state.user_id)
    
    if option == "Make Prediction":
        st.header("🎯 Make Your Prediction")
        
        # Get next market trading day
        market_date_str, market_date_obj = get_next_market_trading_day()
        
        # Check if already made prediction for this market date
        existing_pred = st.session_state.db.get_prediction_by_market_date(st.session_state.user_id, market_date_str)
        
        if existing_pred:
            st.warning("⚠️ You've already made a prediction for this market day!")
            pred_id, user_id, market_date, pred, predicted_change, notes, actual, is_correct, created = existing_pred
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Your Prediction", f"📊 {pred}")
            with col2:
                change_str = f"+{predicted_change:.2f}%" if predicted_change >= 0 else f"{predicted_change:.2f}%"
                st.metric("Predicted Change", change_str)
            
            if notes:
                st.info(f"📝 Notes: {notes}")
            
            # Add edit/reset button if result hasn't come in yet
            if not actual:
                st.divider()
                st.subheader("📝 Edit Your Prediction")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    new_prediction = st.radio(
                        "Update prediction:",
                        ["UP", "DOWN"],
                        index=0 if pred == "UP" else 1,
                        key="edit_pred_radio"
                    )
                
                with col2:
                    new_predicted_change = st.slider(
                        "Update predicted change (%):",
                        -10.0,
                        10.0,
                        float(predicted_change),
                        0.01,
                        format="%.2f%%",
                        key="edit_change_slider"
                    )
                
                with col3:
                    new_notes = st.text_area("Update notes:", value=notes or "", max_chars=200, key="edit_notes")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button("✏️ Update Prediction", use_container_width=True):
                        try:
                            st.session_state.db.update_prediction(pred_id, new_prediction, new_predicted_change, new_notes)
                            st.success("✅ Prediction updated!")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error updating prediction: {e}")
                
                with col2:
                    if st.button("🗑️ Delete & Start Over", use_container_width=True, help="Delete this prediction and make a new one"):
                        try:
                            st.session_state.db.delete_prediction(pred_id)
                            st.success("✅ Prediction deleted! You can now make a new one.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error deleting prediction: {e}")
            
            if actual:
                st.subheader("✅ Result")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Actual Result", f"📈 {actual}")
                with col2:
                    status = "✅ CORRECT!" if is_correct else "❌ INCORRECT"
                    st.metric("Status", status)
                with col3:
                    st.metric("Streak", f"🔥 {stats['streak']}")
            else:
                st.info("⏳ Waiting for market close (3 PM) to determine result...")
        
        else:
            day_name = market_date_obj.strftime("%A")
            st.write(f"Make your prediction for **{market_date_str}** ({day_name}) market movement")
            st.write("You have until **8:30 AM** on that day to make your prediction")
            st.write("Result will be determined at **3:00 PM** on that day")
            
            st.divider()
            
            # Show AI prediction
            st.subheader("🤖 AI Model Prediction")
            ai_pred, ai_change = get_ai_prediction(market_date_str)
            
            if ai_pred and ai_change is not None:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("AI Prediction", f"📊 {ai_pred}")
                with col2:
                    change_str = f"+{ai_change:.2f}%" if ai_change >= 0 else f"{ai_change:.2f}%"
                    st.metric("AI Predicted Change", change_str)
                with col3:
                    st.metric("Direction", "📈 BULLISH" if ai_pred == "UP" else "📉 BEARISH")
                
                # Log AI prediction to database
                try:
                    ai_user_id = st.session_state.db.get_user_id("AI")
                    # Check if AI already made a prediction for this date
                    existing_ai_pred = st.session_state.db.get_predictions_for_date(market_date_str, ai_user_id)
                    if not existing_ai_pred:
                        st.session_state.db.add_prediction(
                            user_id=ai_user_id,
                            market_date=market_date_str,
                            user_prediction=ai_pred,
                            predicted_change=ai_change,
                            notes="AI Model Prediction"
                        )
                except Exception as e:
                    print(f"Error logging AI prediction: {e}")
            else:
                st.warning("⚠️ AI model not ready. Please check back soon.")
            
            st.divider()
            
            # Prediction form
            col1, col2 = st.columns(2)
            
            with col1:
                prediction = st.radio(
                    "🔮 Will the market be UP or DOWN?",
                    ["UP", "DOWN"],
                    horizontal=True
                )
            
            with col2:
                predicted_change = st.slider(
                    "📊 Predicted % change:",
                    -10.0,
                    10.0,
                    0.0,
                    0.01,
                    format="%.2f%%"
                )
            
            notes = st.text_area("📝 Optional notes:", max_chars=200)
            
            if st.button("✅ Submit Prediction", use_container_width=True):
                try:
                    pred_id = st.session_state.db.add_prediction(
                        user_id=st.session_state.user_id,
                        market_date=market_date_str,
                        user_prediction=prediction,
                        predicted_change=predicted_change,
                        notes=notes
                    )
                    st.success(f"✅ Prediction saved!")
                    st.balloons()
                    st.rerun()
                except Exception as e:
                    st.error(f"Error saving prediction: {e}")
    
    elif option == "My Predictions":
        st.header("📊 My Predictions & Streak")
        
        # Display stats
        col1, col2 = st.columns(2)
        with col1:
            st.metric("🔥 Current Streak", stats['streak'])
            st.metric("✅ Correct", stats['correct'])
        
        with col2:
            st.metric("❌ Incorrect", stats['incorrect'])
            st.metric("📊 Total", stats['total'])
        
        col_accuracy = st.columns(1)[0]
        with col_accuracy:
            st.metric("🎯 Accuracy", f"{stats['accuracy']:.1f}%")
        
        st.divider()
        
        # Get user predictions
        all_preds = st.session_state.db.get_user_predictions(st.session_state.user_id)
        
        if len(all_preds) == 0:
            st.info("No predictions yet. Make your first prediction!")
        else:
            pred_data = []
            for pred in all_preds:
                pred_id, user_id, market_date, user_pred, predicted_change, notes, actual, is_correct, created = pred
                
                if actual is None:
                    status = "⏳ Pending"
                    result = "-"
                elif is_correct:
                    status = "✅ Correct"
                    result = actual
                else:
                    status = "❌ Incorrect"
                    result = actual
                
                change_str = f"+{predicted_change:.2f}%" if predicted_change >= 0 else f"{predicted_change:.2f}%"
                pred_data.append({
                    'Market Date': market_date,
                    'Your Prediction': user_pred,
                    'Predicted Change': change_str,
                    'Actual Result': result,
                    'Status': status,
                    'Notes': notes or "",
                })
            
            pred_df = pd.DataFrame(pred_data)
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
    
    elif option == "All Predictions":
        st.header("📋 All Predictions History")
        
        st.write("Compare predictions across all users and see what everyone predicted")
        
        st.divider()
        
        # Get all predictions
        all_predictions = st.session_state.db.get_all_predictions()
        
        if len(all_predictions) == 0:
            st.info("No predictions yet.")
        else:
            # Create a more detailed view grouping by date
            predictions_by_date = {}
            for pred in all_predictions:
                pred_id, user_id, market_date, user_pred, predicted_change, notes, actual, is_correct, created = pred
                
                if market_date not in predictions_by_date:
                    predictions_by_date[market_date] = []
                
                # Get username
                conn = None
                try:
                    conn = st.session_state.db.db_connection()
                    cursor = conn.cursor()
                    cursor.execute('SELECT username FROM users WHERE id = ?', (user_id,))
                    result = cursor.fetchone()
                    username = result[0] if result else "Unknown"
                finally:
                    if conn:
                        conn.close()
                
                if actual is None:
                    status = "⏳ Pending"
                else:
                    status = "✅ CORRECT" if is_correct else "❌ WRONG"
                
                change_str = f"+{predicted_change:.2f}%" if predicted_change >= 0 else f"{predicted_change:.2f}%"
                predictions_by_date[market_date].append({
                    'Player': username,
                    'Prediction': user_pred,
                    'Predicted Change': change_str,
                    'Actual Result': actual or "-",
                    'Status': status,
                })
            
            # Display predictions sorted by date (newest first)
            for date in sorted(predictions_by_date.keys(), reverse=True):
                st.subheader(f"📅 {date}")
                
                date_preds = predictions_by_date[date]
                date_df = pd.DataFrame(date_preds)
                st.dataframe(date_df, use_container_width=True, hide_index=True)
                
                # Show summary for this date if results are in
                if date_preds[0]['Actual Result'] != "-":
                    actual_result = date_preds[0]['Actual Result']
                    correct_count = sum(1 for p in date_preds if p['Status'] == "✅ CORRECT")
                    wrong_count = sum(1 for p in date_preds if p['Status'] == "❌ WRONG")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Actual Result", f"📈 {actual_result}")
                    with col2:
                        st.metric("✅ Correct", correct_count)
                    with col3:
                        st.metric("❌ Wrong", wrong_count)
                    with col4:
                        accuracy = (correct_count / len(date_preds) * 100) if len(date_preds) > 0 else 0
                        st.metric("📊 Accuracy", f"{accuracy:.1f}%")
                
                st.divider()
    
    elif option == "Leaderboard":
        st.header("🏆 Leaderboard")
        
        # Get next market date
        market_date_str, _ = get_next_market_trading_day()
        
        # Get all predictions for today
        today_str = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d")
        all_predictions = st.session_state.db.get_all_predictions()
        today_preds = [p for p in all_predictions if p[2] == today_str]
        
        # Check if today's result is already stored
        stored_result = st.session_state.db.get_market_result(today_str)
        
        # Manual result entry section
        st.subheader(f"📊 Update Market Result for {today_str}")
        
        if stored_result:
            st.success(f"✅ Market result already recorded: **{stored_result}**")
        else:
            st.warning("⚠️ Market result not yet recorded")
        
        # Show button to update result
        col1, col2 = st.columns(2)
        
        with col1:
            result_choice = st.radio("Market went:", ["UP", "DOWN"], key="market_result_choice")
        
        with col2:
            if st.button("📈 Update Market Result", use_container_width=True):
                # Store the market result
                st.session_state.db.store_market_result(today_str, result_choice)
                
                # Get all predictions for today and update them
                all_predictions = st.session_state.db.get_all_predictions()
                today_preds = [p for p in all_predictions if p[2] == today_str]
                
                updated_count = 0
                for pred in today_preds:
                    pred_id, user_id, market_date, user_pred, predicted_change, notes, actual, is_correct, created = pred
                    
                    # Only update if not already updated
                    if actual is None:
                        is_correct_result = (user_pred == result_choice)
                        st.session_state.db.update_result(pred_id, result_choice, is_correct_result)
                        updated_count += 1
                
                st.success(f"✅ Market result updated to **{result_choice}**! Updated {updated_count} predictions.")
                st.rerun()
        
        st.divider()
        
        # Show AI prediction for next market day
        st.subheader("🤖 AI Prediction for Next Market Day")
        
        # Get next market date
        next_market_date_str, _ = get_next_market_trading_day()
        
        if st.button("🔮 Get AI Prediction for " + next_market_date_str, use_container_width=True):
            ai_pred, ai_conf = get_ai_prediction(next_market_date_str)
            
            if ai_pred and ai_conf:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("AI Prediction", f"📊 {ai_pred}")
                with col2:
                    change_str = f"+{ai_conf:.2f}%" if ai_conf >= 0 else f"{ai_conf:.2f}%"
                    st.metric("AI Predicted Change", change_str)
                with col3:
                    st.metric("Direction", "📈 BULLISH" if ai_pred == "UP" else "📉 BEARISH")
            else:
                st.warning("⚠️ Could not generate AI prediction at this time.")
        
        st.divider()
        
        # Filter to only show verified predictions (not pending)
        verified_preds = [p for p in today_preds if p[6] is not None]
        
        if len(verified_preds) > 0:
            st.subheader(f"📅 Today's Verified Predictions ({today_str})")
            
            today_data = []
            for pred in verified_preds:
                pred_id, user_id, market_date, user_pred, predicted_change, notes, actual, is_correct, created = pred
                
                # Get username
                conn = None
                try:
                    conn = st.session_state.db.db_connection()
                    cursor = conn.cursor()
                    cursor.execute('SELECT username FROM users WHERE id = ?', (user_id,))
                    result = cursor.fetchone()
                    username = result[0] if result else "Unknown"
                finally:
                    if conn:
                        conn.close()
                
                status = "✅ CORRECT" if is_correct else "❌ WRONG"
                
                change_str = f"+{predicted_change:.2f}%" if predicted_change >= 0 else f"{predicted_change:.2f}%"
                today_data.append({
                    'Player': username,
                    'Prediction': f"📊 {user_pred}",
                    'Predicted Change': change_str,
                    'Actual Result': actual,
                    'Status': status,
                })
            
            today_df = pd.DataFrame(today_data)
            st.dataframe(today_df, use_container_width=True, hide_index=True)
            
            st.divider()
        else:
            st.info(f"⏳ No verified predictions yet for {today_str}. Market closes at 3 PM.")
            st.divider()
        
        # Show AI prediction for today
        st.subheader("🤖 AI Model's Today Prediction")
        ai_pred, ai_conf = get_ai_prediction(today_str)
        
        if ai_pred and ai_conf:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("AI Prediction", f"📊 {ai_pred}")
            with col2:
                change_str = f"+{ai_conf:.2f}%" if ai_conf >= 0 else f"{ai_conf:.2f}%"
                st.metric("AI Predicted Change", change_str)
            with col3:
                st.metric("Direction", "📈 BULLISH" if ai_pred == "UP" else "📉 BEARISH")
        else:
            st.warning("⚠️ AI model not ready yet.")
        
        st.divider()
        
        # Overall leaderboard
        st.subheader("🏅 Overall Leaderboard")
        leaderboard = st.session_state.db.get_leaderboard()
        
        if len(leaderboard) == 0:
            st.info("No predictions yet.")
        else:
            lb_data = []
            for i, entry in enumerate(leaderboard, 1):
                lb_data.append({
                    '🏅 Rank': i,
                    'Player': entry['username'],
                    '🔥 Streak': entry['streak'],
                    '✅ Correct': entry['correct'],
                    '❌ Wrong': entry['total'] - entry['correct'],
                    '🎯 Accuracy': f"{entry['accuracy']:.1f}%"
                })
            
            lb_df = pd.DataFrame(lb_data)
            st.dataframe(lb_df, use_container_width=True, hide_index=True)
            
            # Highlight current user
            current_rank = next((i+1 for i, e in enumerate(leaderboard) if e['username'] == st.session_state.username), None)
            if current_rank:
                st.info(f"📍 You are ranked **#{current_rank}** out of {len(leaderboard)} players")
    
    elif option == "Invite Friends":
        st.header("👥 Invite Friends")
        
        st.write("Generate a shareable invite code to let friends join your prediction group!")
        
        col1, col2 = st.columns(2)
        with col1:
            max_uses = st.number_input("Max users (0 for unlimited):", min_value=0, value=10)
        
        with col2:
            if st.button("🔗 Generate Invite Code", use_container_width=True):
                code = st.session_state.db.generate_invite_code(st.session_state.user_id, max_uses if max_uses > 0 else None)
                st.session_state.generated_code = code
                st.success(f"✅ Invite code generated!")
        
        if 'generated_code' in st.session_state:
            st.divider()
            st.subheader("Share this code with friends:")
            st.code(st.session_state.generated_code, language="text")
            st.write("They can paste this code when registering to join your group!")
    

# Main app logic
if st.session_state.user_id is None:
    show_login_page()
else:
    show_main_app()

# Footer
st.divider()
st.caption("📈 S&P 500 Market Predictor | Multi-user competitive predictions")
