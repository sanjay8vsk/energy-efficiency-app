import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import os

st.set_page_config(page_title="Energy Efficiency Predictor")

MODEL_DIR = "models"
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
MODEL_Y1_PATH = os.path.join(MODEL_DIR, "nn_y1_grid.keras")
MODEL_Y2_PATH = os.path.join(MODEL_DIR, "nn_y2_grid.keras")

@st.cache_resource
def load_artifacts():
    scaler = joblib.load(SCALER_PATH)
    model_y1 = tf.keras.models.load_model(MODEL_Y1_PATH)
    model_y2 = tf.keras.models.load_model(MODEL_Y2_PATH)
    return scaler, model_y1, model_y2

st.title("Energy Efficiency Predictor")

scaler, model_y1, model_y2 = load_artifacts()

cols = st.columns(8)
names = ['X1','X2','X3','X4','X5','X6','X7','X8']
default = [0.85,700,300,150,7,2,0.1,2]
inputs = []

for i,c in enumerate(cols):
    inputs.append(c.number_input(names[i], value=float(default[i])))

if st.button("Predict"):
    X = np.array(inputs).reshape(1,-1)
    Xs = scaler.transform(X)
    y1 = float(model_y1.predict(Xs).ravel()[0])
    y2 = float(model_y2.predict(Xs).ravel()[0])

    st.success(f"Heating Load (Y1): {y1:.2f}")
    st.success(f"Cooling Load (Y2): {y2:.2f}")

uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    if all(col in df.columns for col in names):
        X = df[names].values
        Xs = scaler.transform(X)
        df["Pred_Y1"] = model_y1.predict(Xs).ravel()
        df["Pred_Y2"] = model_y2.predict(Xs).ravel()
        st.dataframe(df)
        st.download_button("Download Predictions", df.to_csv(index=False), "preds.csv")
    else:
        st.error(f"CSV must contain columns: {names}")
