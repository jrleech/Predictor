"""Streamlit web app for S&P 500 predictions"""

import streamlit as st
import sys
import os
import pandas as pd
from datetime import datetime, timedelta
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

# Title
st.title("📈 S&P 500 Market Predictor")
st.write("AI-powered prediction for tomorrow's S&P 500 movement")

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
    st.session_state.data = None
    st.session_state.feature_engineer = None
    st.session_state.db = PredictionDatabase()
else:
    if st.session_state.db is None:
        st.session_state.db = PredictionDatabase()

# Sidebar for options
with st.sidebar:
    st.header("⚙️ Options")
    option = st.radio(
        "Choose action:",
        ["Make Prediction", "My Predictions", "AI Model", "Train New Model"]
    )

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
            data = data_fetcher.fetch_data(days_back=1000)  # Get more days for stability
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

if option == "Make Prediction":
    st.header("🎯 Make Your Prediction")
    
    # Get today and tomorrow dates
    today = datetime.now().strftime("%Y-%m-%d")
    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    
    # Check if market is open (Monday-Friday)
    market_open_time = datetime.now().replace(hour=8, minute=30, second=0, microsecond=0)
    
    # Check if already made prediction today
    existing_pred = st.session_state.db.get_prediction_by_market_date(tomorrow)
    
    if existing_pred:
        st.warning("⚠️ You've already made a prediction for tomorrow!")
        pred_id, pred_date, market_date, pred, confidence, notes, actual, is_correct, created = existing_pred
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Your Prediction", f"📊 {pred}")
        with col2:
            st.metric("Your Confidence", f"{confidence}%")
        
        if notes:
            st.info(f"📝 Notes: {notes}")
        
        if actual:
            st.subheader("✅ Result")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Actual Result", f"📈 {actual}")
            with col2:
                status = "✅ CORRECT!" if is_correct else "❌ INCORRECT"
                st.metric("Status", status)
            with col3:
                st.metric("Streak", f"🔥 {st.session_state.db.get_streak()}")
        else:
            st.info("⏳ Waiting for market close (3 PM) to determine result...")
    
    else:
        st.write(f"Make your prediction for **{tomorrow}** market movement")
        st.write("You have until **8:30 AM tomorrow** to make your prediction")
        st.write("Result will be determined at **3:00 PM tomorrow**")
        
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
                    market_date=tomorrow,
                    user_prediction=prediction,
                    confidence=confidence,
                    notes=notes
                )
                st.success(f"✅ Prediction saved! ID: {pred_id}")
                st.balloons()
                
                # Rerun to show the prediction
                st.rerun()
            except Exception as e:
                st.error(f"Error saving prediction: {e}")

elif option == "My Predictions":
    st.header("📊 My Prediction History & Streak")
    
    # Get stats
    stats = st.session_state.db.get_stats()
    
    # Display stats - responsive grid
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
    
    # Get all predictions
    all_preds = st.session_state.db.get_all_predictions()
    
    if len(all_preds) == 0:
        st.info("No predictions yet. Make your first prediction!")
    else:
        # Create dataframe for display
        pred_data = []
        for pred in all_preds:
            pred_id, pred_date, market_date, user_pred, confidence, notes, actual, is_correct, created = pred
            
            # Determine status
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
                'Made On': pred_date
            })
        
        pred_df = pd.DataFrame(pred_data)
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
    
    # Button to update results (admin function)
    st.divider()
    st.subheader("🔄 Update Results")
    
    # Find pending predictions
    all_preds = st.session_state.db.get_all_predictions()
    pending = [p for p in all_preds if p[6] is None]  # actual_result is None
    
    if len(pending) > 0:
        st.write(f"Found {len(pending)} pending predictions to update")
        
        for pred in pending:
            pred_id, pred_date, market_date, user_pred, confidence, notes, actual, is_correct, created = pred
            
            # Check if market date has passed
            market_datetime = datetime.strptime(market_date, "%Y-%m-%d")
            market_close = market_datetime.replace(hour=15, minute=0)  # 3 PM
            
            if datetime.now() > market_close:
                st.write(f"**{market_date}**: Your prediction was {user_pred}")
                
                col1, col2 = st.columns(2)
                with col1:
                    actual_result = st.radio(
                        f"What was the actual result for {market_date}?",
                        ["UP", "DOWN"],
                        key=f"result_{pred_id}"
                    )
                
                with col2:
                    if st.button(f"✅ Confirm Result", key=f"confirm_{pred_id}"):
                        is_correct = (actual_result == user_pred)
                        st.session_state.db.update_result(pred_id, actual_result, is_correct)
                        st.success("Result updated!")
                        st.rerun()
                st.divider()
    else:
        st.info("No pending predictions to update")

elif option == "AI Model":
    st.header("🤖 AI Model Prediction")
    
    predictor, data, feature_engineer = load_models()
    
    if predictor is None:
        st.warning("⚠️ Models not trained yet. Train a new model first!")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🎯 Make AI Prediction", key="predict_btn", use_container_width=True):
                try:
                    # Get latest features
                    recent_data = data.tail(1)
                    features = feature_engineer.features_list
                    X_latest = recent_data[features].values
                    X_scaled = feature_engineer.scaler.transform(X_latest)
                    
                    # Make prediction
                    prediction = predictor.predict_single(X_scaled)
                    
                    st.session_state.last_prediction = prediction
                except Exception as e:
                    st.error(f"Error making prediction: {e}")
        
        # Display prediction results
        if hasattr(st.session_state, 'last_prediction'):
            pred = st.session_state.last_prediction
            
            # Big prediction display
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
                st.metric("Confidence Score", f"{pred['confidence']:.1%}")
            
            # Detailed metrics
            st.subheader("📊 Detailed Metrics")
            
            metrics_data = {
                'Metric': ['Market Probability (Up)', 'Model Confidence', 'RF Confidence', 'SVM Confidence'],
                'Value': [
                    f"{pred['average_probability']:.2%}",
                    f"{pred['confidence']:.2%}",
                    f"{pred['rf_confidence']:.2%}" if pred['rf_confidence'] else "N/A",
                    f"{pred['svm_confidence']:.2%}" if pred['svm_confidence'] else "N/A"
                ]
            }
            
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
            
            # Interpretation
            st.subheader("💡 Interpretation")
            
            if pred['confidence'] > 0.7:
                st.success("✅ High confidence prediction - Models are in strong agreement")
            elif pred['confidence'] > 0.5:
                st.info("ℹ️ Medium confidence - Models show moderate agreement")
            else:
                st.warning("⚠️ Low confidence - Models are uncertain, use with caution")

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
                
                st.success("✅ Models trained and saved!")
                
                # Show metrics
                st.subheader("📊 Model Performance")
                metrics = model_trainer.get_metrics()
                
                for model_name, scores in metrics.items():
                    st.write(f"**{model_name}**")
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Accuracy", f"{scores['accuracy']:.2%}")
                    col2.metric("Precision", f"{scores['precision']:.2%}")
                    col3.metric("Recall", f"{scores['recall']:.2%}")
                    col4.metric("F1-Score", f"{scores['f1']:.2%}")

# Footer
st.divider()
st.caption("🤖 Powered by Random Forest, SVM, and Neural Networks | Data from Yahoo Finance")
