"""Streamlit web app for S&P 500 predictions with user accounts - v1.1"""

import streamlit as st
import sys
import os
import pandas as pd
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import yfinance as yf

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_fetcher import DataFetcher
from feature_engineer import FeatureEngineer
from model_trainer import ModelTrainer
from predictor import Predictor
from prediction_database import PredictionDatabase
import warnings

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
    except Exception as e:
        st.error(f"❌ Database initialization error: {str(e)}")
        print(f"[app.py] Database init error: {str(e)}")
        import traceback
        traceback.print_exc()
        st.session_state.db = None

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



# Load models
@st.cache_resource
def load_models():
    """Load trained models"""
    try:
        data_fetcher = DataFetcher()
        data = data_fetcher.load_data()
        
        # If no local data, fetch fresh data
        if data is None or len(data) < 50:
            st.info("📊 Fetching fresh market data...")
            data = data_fetcher.fetch_data(days_back=1000)
            if data is None or len(data) < 50:
                st.error("❌ Unable to fetch sufficient market data. Please try again later.")
                return None, None, None
            
            data_fetcher.add_daily_return()
            data_fetcher.add_target_label()
            data_fetcher.save_data()
        
        # Add returns if not present
        if 'Daily_Return' not in data.columns:
            data_fetcher.add_daily_return()
        if 'Target' not in data.columns:
            data_fetcher.add_target_label()
        
        data = data_fetcher.get_data()
        
        if data is None or len(data) < 50:
            st.error("❌ Insufficient data after processing")
            return None, None, None
        
        feature_engineer = FeatureEngineer()
        data = feature_engineer.engineer_features(data)
        
        try:
            X_train, X_test, y_train, y_test = feature_engineer.prepare_for_training(data)
        except ValueError as ve:
            st.error(f"❌ Data preparation error: {ve}")
            return None, None, None
        
        model_trainer = ModelTrainer()
        model_trainer.load_models()
        
        # If models don't exist locally, train them
        if model_trainer.rf_model is None or model_trainer.svm_model is None:
            st.info("🤖 Training models for first time...")
            try:
                model_trainer.train_all_models(X_train, y_train, X_test, y_test)
                model_trainer.save_models()
                st.success("✅ Models trained and cached!")
            except Exception as train_error:
                st.error(f"❌ Model training error: {train_error}")
                return None, None, None
        
        predictor = Predictor(
            rf_model=model_trainer.rf_model,
            svm_model=model_trainer.svm_model,
            nn_model=model_trainer.nn_model,
            scaler=feature_engineer.scaler
        )
        
        return predictor, data, feature_engineer
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return None, None, None


# Main app
def show_main_app():
    """Show main application"""
    st.title(f"📈 S&P 500 Market Predictor")
    st.write(f"Welcome, **{st.session_state.username}**!")
    
    # Sidebar with navigation and logout
    with st.sidebar:
        st.header(f"👤 {st.session_state.username}")
        
        # Build navigation options
        nav_options = ["Make Prediction", "My Predictions", "Leaderboard", "AI Model", "Invite Friends", "Train New Model"]
        
        # Add Admin option if user is admin
        if st.session_state.db.is_admin(st.session_state.user_id):
            nav_options.insert(5, "🔧 Admin Panel")
        
        nav_options.append("Logout")
        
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
            pred_id, user_id, market_date, pred, confidence, notes, actual, is_correct, created = existing_pred
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Your Prediction", f"📊 {pred}")
            with col2:
                st.metric("Your Confidence", f"{confidence}%")
            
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
                    new_confidence = st.slider("Update confidence:", 1, 100, confidence, key="edit_conf_slider")
                
                with col3:
                    new_notes = st.text_area("Update notes:", value=notes or "", max_chars=200, key="edit_notes")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button("✏️ Update Prediction", use_container_width=True):
                        try:
                            st.session_state.db.update_prediction(pred_id, new_prediction, new_confidence, new_notes)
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
            
            # Prediction form
            col1, col2 = st.columns(2)
            
            with col1:
                prediction = st.radio(
                    "🔮 Will the market be UP or DOWN?",
                    ["UP", "DOWN"],
                    horizontal=True
                )
            
            with col2:
                confidence = st.slider("📊 Your confidence level:", 1, 100, 50)
            
            notes = st.text_area("📝 Optional notes:", max_chars=200)
            
            if st.button("✅ Submit Prediction", use_container_width=True):
                try:
                    pred_id = st.session_state.db.add_prediction(
                        user_id=st.session_state.user_id,
                        market_date=market_date_str,
                        user_prediction=prediction,
                        confidence=confidence,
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
                pred_id, user_id, market_date, user_pred, confidence, notes, actual, is_correct, created = pred
                
                if actual is None:
                    status = "⏳ Pending"
                    result = "-"
                elif is_correct:
                    status = "✅ Correct"
                    result = actual
                else:
                    status = "❌ Incorrect"
                    result = actual
                
                pred_data.append({
                    'Market Date': market_date,
                    'Your Prediction': user_pred,
                    'Confidence': f"{confidence}%",
                    'Actual Result': result,
                    'Status': status,
                })
            
            pred_df = pd.DataFrame(pred_data)
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
        
        # Update results
        st.divider()
        st.subheader("🔄 Update Results")
        
        all_preds = st.session_state.db.get_user_predictions(st.session_state.user_id)
        pending = [p for p in all_preds if p[6] is None]
        
        if len(pending) > 0:
            st.write(f"Found {len(pending)} pending predictions")
            
            for pred in pending:
                pred_id, user_id, market_date, user_pred, confidence, notes, actual, is_correct, created = pred
                
                market_datetime = datetime.strptime(market_date, "%Y-%m-%d")
                market_close = market_datetime.replace(hour=15, minute=0, tzinfo=ZoneInfo("America/Chicago"))
                
                if datetime.now(ZoneInfo("America/Chicago")) > market_close:
                    st.write(f"**{market_date}**: You predicted {user_pred}")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        actual_result = st.radio(
                            f"What was the actual result for {market_date}?",
                            ["UP", "DOWN"],
                            key=f"result_{pred_id}"
                        )
                    
                    with col2:
                        if st.button(f"✅ Confirm", key=f"confirm_{pred_id}"):
                            is_correct = (actual_result == user_pred)
                            st.session_state.db.update_result(pred_id, actual_result, is_correct)
                            st.success("Result updated!")
                            st.rerun()
                    st.divider()
        else:
            st.info("No pending predictions to update")
    
    elif option == "Leaderboard":
        st.header("🏆 Leaderboard")
        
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
    
    elif option == "AI Model":
        st.header("🤖 AI Model Prediction")
        
        predictor, data, feature_engineer = load_models()
        
        if predictor is None:
            st.warning("⚠️ Models not ready yet...")
        else:
            if st.button("🎯 Get AI Prediction", use_container_width=True):
                try:
                    recent_data = data.tail(1)
                    features = feature_engineer.features_list
                    X_latest = recent_data[features].values
                    X_scaled = feature_engineer.scaler.transform(X_latest)
                    
                    prediction = predictor.predict_single(X_scaled)
                    st.session_state.last_prediction = prediction
                except Exception as e:
                    st.error(f"Error: {e}")
            
            if hasattr(st.session_state, 'last_prediction'):
                pred = st.session_state.last_prediction
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if pred['prediction_label'] == 'GREEN':
                        st.markdown("""
                        <div style='text-align: center; padding: 20px; background-color: #90EE90; border-radius: 10px;'>
                            <h1>🟢 GREEN DAY</h1>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div style='text-align: center; padding: 20px; background-color: #FFB6C6; border-radius: 10px;'>
                            <h1>🔴 RED DAY</h1>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.metric("Confidence", f"{pred['confidence']:.1%}")
                
                st.subheader("📊 Detailed Metrics")
                metrics_data = {
                    'Metric': ['Market Probability', 'Model Confidence', 'RF Confidence', 'SVM Confidence'],
                    'Value': [
                        f"{pred['average_probability']:.2%}",
                        f"{pred['confidence']:.2%}",
                        f"{pred['rf_confidence']:.2%}" if pred['rf_confidence'] else "N/A",
                        f"{pred['svm_confidence']:.2%}" if pred['svm_confidence'] else "N/A"
                    ]
                }
                
                metrics_df = pd.DataFrame(metrics_data)
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    
    elif option == "Train New Model":
        st.header("🚀 Train New Model")
        
        st.write("Fetch fresh data and retrain all models")
        
        days_back = st.slider("Days of historical data:", 100, 1000, 500, 50)
        
        if st.button("🎯 Start Training", use_container_width=True):
            with st.spinner("Fetching data..."):
                data_fetcher = DataFetcher()
                data = data_fetcher.fetch_data(days_back=days_back)
                
                if data is None:
                    st.error("Failed to fetch data")
                else:
                    data_fetcher.add_daily_return()
                    data_fetcher.add_target_label()
                    data = data_fetcher.get_data()
                    data_fetcher.save_data()
                    
                    with st.spinner("Engineering features..."):
                        feature_engineer = FeatureEngineer()
                        data = feature_engineer.engineer_features(data)
                    
                    with st.spinner("Preparing data..."):
                        X_train, X_test, y_train, y_test = feature_engineer.prepare_for_training(data)
                    
                    with st.spinner("Training models..."):
                        model_trainer = ModelTrainer()
                        model_trainer.train_all_models(X_train, y_train, X_test, y_test)
                        model_trainer.save_models()
                    
                    st.success("✅ Models trained!")
                    
                    st.subheader("📊 Performance")
                    metrics = model_trainer.get_metrics()
                    
                    for model_name, scores in metrics.items():
                        st.write(f"**{model_name}**")
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Accuracy", f"{scores['accuracy']:.2%}")
                        col2.metric("Precision", f"{scores['precision']:.2%}")
                        col3.metric("Recall", f"{scores['recall']:.2%}")
                        col4.metric("F1-Score", f"{scores['f1']:.2%}")
    
    elif option == "🔧 Admin Panel":
        if not st.session_state.db.is_admin(st.session_state.user_id):
            st.error("❌ You don't have admin access")
        else:
            st.header("🔧 Admin Panel")
            st.write("Manage users and their predictions")
            
            st.divider()
            st.subheader("👥 All Users")
            
            users = st.session_state.db.get_all_users_with_predictions()
            
            if len(users) == 0:
                st.info("No users found")
            else:
                for user in users:
                    with st.expander(f"👤 {user['username']} - {user['total_predictions']} predictions ({user['accuracy']:.0f}% accuracy)"):
                        st.write(f"**User ID:** {user['user_id']}")
                        st.write(f"**Created:** {user['created_at']}")
                        
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total Predictions", user['total_predictions'])
                        col2.metric("Correct", user['correct'])
                        col3.metric("Accuracy", f"{user['accuracy']:.1f}%")
                        
                        st.divider()
                        st.write("**User Management:**")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            new_password = st.text_input(
                                "Reset Password",
                                key=f"pwd_reset_{user['user_id']}",
                                placeholder="Enter new temporary password",
                                type="password"
                            )
                            if st.button("🔑 Reset Password", key=f"reset_btn_{user['user_id']}"):
                                if new_password:
                                    if st.session_state.db.reset_user_password(user['user_id'], new_password):
                                        st.success(f"✅ Password reset for {user['username']}")
                                    else:
                                        st.error("❌ Failed to reset password")
                                else:
                                    st.warning("⚠️ Please enter a password")
                        
                        with col2:
                            if st.button("🗑️ Delete User", key=f"delete_user_{user['user_id']}", help="Delete this user and all their predictions"):
                                if st.session_state.db.delete_user(user['user_id']):
                                    st.success(f"✅ User '{user['username']}' deleted")
                                    st.rerun()
                                else:
                                    st.error("❌ Failed to delete user")
                        
                        st.divider()
                        st.write("**User Predictions:**")
                        
                        user_preds = st.session_state.db.get_user_predictions_admin(user['user_id'])
                        
                        if len(user_preds) == 0:
                            st.write("No predictions")
                        else:
                            for pred in user_preds:
                                pred_id, market_date, prediction, confidence, actual, is_correct, created = pred
                                
                                status = "✅" if is_correct else ("❌" if is_correct is False else "⏳")
                                if actual is None:
                                    status_text = "Pending"
                                elif is_correct:
                                    status_text = "Correct"
                                else:
                                    status_text = "Incorrect"
                                
                                col1, col2, col3, col4, col5 = st.columns([2, 1.5, 1, 1.5, 1])
                                col1.write(f"{market_date}")
                                col2.write(f"Pred: {prediction}")
                                col3.write(f"Conf: {confidence}%")
                                col4.write(f"Result: {actual or '-'}")
                                
                                if col5.button("🗑️ Delete", key=f"del_{pred_id}"):
                                    if st.session_state.db.delete_prediction(pred_id):
                                        st.success(f"Deleted prediction {pred_id}")
                                        st.rerun()


# Main app logic
if st.session_state.user_id is None:
    show_login_page()
else:
    show_main_app()

# Footer
st.divider()
st.caption("🤖 Powered by ML | 👥 Multi-user competitive predictions")
