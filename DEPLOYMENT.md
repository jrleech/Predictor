# Deployment Guide - Streamlit Cloud (Student Account)

## 🎓 Deploy with Student Account

### Step 1: Prepare Repository

1. **Initialize Git** (if not already done):
```bash
git init
git add .
git commit -m "Initial commit - S&P 500 Predictor App"
```

2. **Create GitHub Account** (if needed):
   - Go to [github.com](https://github.com)
   - Sign up with your student email
   - Create a new repository called `sp500-predictor`

3. **Push Code to GitHub**:
```bash
git remote add origin https://github.com/YOUR_USERNAME/sp500-predictor.git
git branch -M main
git push -u origin main
```

---

### Step 2: Deploy to Streamlit Cloud

1. **Go to Streamlit Cloud**: https://share.streamlit.io

2. **Sign in with GitHub**
   - Click "Sign in"
   - Authorize Streamlit to access your GitHub account
   - Your student email gets free tier benefits!

3. **Deploy App**:
   - Click "New app"
   - Select your repository: `sp500-predictor`
   - Select branch: `main`
   - Set main file: `app.py`
   - Click "Deploy"

4. **Wait ~5 minutes** for deployment to complete

5. **Share Your URL**: `https://[your-username]-sp500-predictor.streamlit.app`

---

## 📱 Mobile Optimization

The app is now optimized for iPhone/mobile:

✅ **Responsive layout** - Adapts to screen size
✅ **Collapsed sidebar** - More space on mobile
✅ **Stack metrics** - 2x2 instead of 5 columns
✅ **Large buttons** - Easy to tap on phone
✅ **Auto-scaling text** - Readable on small screens

---

## 🔄 Updates & Maintenance

**Updating the app is easy:**

1. Make changes locally
2. Push to GitHub:
```bash
git add .
git commit -m "Your changes"
git push
```

3. Streamlit Cloud auto-deploys within seconds!

---

## 💾 Database (Important for Multi-User)

Currently uses local SQLite (`data/predictions.db`).

**For shared use, consider upgrading to cloud DB:**

### Option A: Keep SQLite (Works for now)
- Simple, works on Streamlit Cloud free tier
- Good for <10 active users
- Predictions stored permanently

### Option B: PostgreSQL (Scalable)
```bash
pip install streamlit-cloud-postgres
```
Then update `prediction_database.py` to use PostgreSQL connection.

**Free PostgreSQL:**
- [Railway.app](https://railway.app) - Free with student account
- [Supabase](https://supabase.com) - Free tier

---

## 🔒 Security (Optional)

For sensitive data, use Streamlit secrets:

1. In Streamlit Cloud dashboard:
   - Go to app settings → Secrets
   - Add your secrets (API keys, DB credentials)

2. Access in code:
```python
import streamlit as st
api_key = st.secrets["your_key"]
```

---

## 📊 Monitoring

Streamlit Cloud provides:
- ✅ Free tier monitoring
- ✅ App logs
- ✅ Performance metrics
- ✅ Error tracking

---

## ❓ Troubleshooting

**"ModuleNotFoundError"**
- Check `requirements.txt` has all imports
- Ensure all packages are listed with versions

**"Port already in use"**
- Streamlit Cloud assigns ports automatically
- Not an issue on cloud deployment

**"Data not persisting"**
- Streamlit Cloud resets file system periodically
- Solution: Use cloud database (PostgreSQL/Supabase)

---

## 📈 Free Tier Limits (Student)

✅ **1 app active**
✅ **Unlimited deployments**
✅ **Unlimited updates**
❌ 5 second inactivity timeout (wakes up on refresh)
❌ 1 GB storage
❌ 2 vCPU resource

**Upgrade only if:** App gets popular and needs better performance

---

## 🚀 Next Steps

1. Push code to GitHub ✅
2. Deploy on Streamlit Cloud ✅
3. Share link with others ✅
4. Monitor predictions and update as markets close ✅

**That's it! Your app is live! 🎉**
