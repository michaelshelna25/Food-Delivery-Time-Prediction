# 🛵 Food Delivery Time Prediction

Ever wondered how long a food order will actually take before you hit checkout? This is a simple Streamlit web app powered by **XGBoost** that estimates delivery time using order details, delivery partner info, and real-time conditions.

## What It Does
- Lets you plug in order and delivery details through an easy multi-page Streamlit screen
- Predicts estimated delivery time on the spot using a trained **XGBoost Regressor**
- Runs your inputs through the same preprocessing steps used during training via `encoder.sav` and `scaler.sav`

## Files in This Repo
- `app3.py` — The Streamlit app itself
- `requirements.txt` — Python packages you need to install
- `xgb.sav` — Saved XGBoost regression model
- `scaler.sav` — Saved feature scaler
- `encoder.sav` — Saved categorical encoder
- `delivery-staff-ride.png` — Rider illustration shown in the app

## Getting It Running Locally

1. **Clone the repo**
   ```bash
   git clone [https://github.com/michaelshelna25/Food-Delivery-Time-Prediction.git](https://github.com/michaelshelna25/Food-Delivery-Time-Prediction.git)
   cd Food-Delivery-Time-Prediction
   ```

2. **Install the required packages**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the app**
   ```bash
   streamlit run app3.py
   ```

## Built With
- **Streamlit** for the web interface
- **XGBoost**, **Scikit-learn**, and **NumPy** for preprocessing and prediction
- **Pillow** for image handling
