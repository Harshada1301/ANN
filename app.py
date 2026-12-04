import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="ANN Predictor", page_icon="🧠", layout="centered")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "ann.pkl")
SCALER_PATH = os.path.join(BASE, "scaler.pkl")  # optional: only used if present


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_scaler():
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            return pickle.load(f)
    return None


model = load_model()
scaler = load_scaler()
n_features = int(model.input_shape[-1])  # 11 for this model

st.title("🧠 ANN Prediction App")
st.caption(
    f"Keras Sequential model · {n_features} inputs → Dense(20) → Dense(25) → Dense(1, sigmoid)"
)

# ---------------------------------------------------------------------------
# Input form.
# ASSUMPTION: the model looks like the bank-customer-churn model
# (11 inputs after one-hot encoding). If your training column order/names are
# different, edit FEATURES below (order MUST match your training data).
# ---------------------------------------------------------------------------
with st.form("inputs"):
    c1, c2 = st.columns(2)
    with c1:
        credit_score = st.number_input("Credit Score", 300, 900, 650)
        age = st.number_input("Age", 18, 100, 40)
        tenure = st.number_input("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Balance", 0.0, 300000.0, 50000.0, step=1000.0)
        num_products = st.number_input("Number of Products", 1, 4, 1)
    with c2:
        salary = st.number_input("Estimated Salary", 0.0, 300000.0, 60000.0, step=1000.0)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        has_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
        active = st.selectbox("Is Active Member?", ["Yes", "No"])
    submitted = st.form_submit_button("Predict", use_container_width=True)

FEATURES = [
    credit_score,
    age,
    tenure,
    balance,
    num_products,
    1 if has_card == "Yes" else 0,
    1 if active == "Yes" else 0,
    salary,
    1 if geography == "Germany" else 0,   # Geography_Germany
    1 if geography == "Spain" else 0,     # Geography_Spain
    1 if gender == "Male" else 0,         # Gender_Male
]

if len(FEATURES) != n_features:
    st.error(f"Model expects {n_features} inputs but the form provides {len(FEATURES)}.")
    st.stop()

if submitted:
    X = np.array([FEATURES], dtype="float32")
    if scaler is not None:
        X = scaler.transform(X).astype("float32")
    else:
        st.warning("No scaler.pkl found – raw values are fed to the model. "
                   "If you scaled data during training, add scaler.pkl next to app.py.")
    prob = float(model.predict(X, verbose=0)[0][0])
    label = "Positive (1)" if prob >= 0.5 else "Negative (0)"

    st.subheader("Result")
    st.metric("Predicted class", label)
    st.progress(min(max(prob, 0.0), 1.0), text=f"Probability: {prob:.2%}")
