import streamlit as st
import pickle
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# -------------------------------
# Load the trained model
# -------------------------------
with open("plant_growth_model.pkl", "rb") as file:
    model = pickle.load(file)

# Create PolynomialFeatures (same degree used during training)
poly = PolynomialFeatures(degree=4)

# Fit transformer on a range of values
# (Ideally, save the transformer during training.
# This works because PolynomialFeatures doesn't learn data statistics.)
poly.fit(np.arange(1, 101).reshape(-1, 1))

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(
    page_title="Plant Growth Prediction",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Plant Growth Prediction")
st.write("Predict the height of a plant based on the number of days after planting.")

days = st.number_input(
    "Days After Planting",
    min_value=1.0,
    max_value=100.0,
    value=10.0,
    step=0.5
)

if st.button("Predict Plant Height"):

    # Convert input into polynomial features
    input_data = np.array([[days]])
    input_poly = poly.transform(input_data)

    # Prediction
    prediction = model.predict(input_poly)

    st.success(f"🌿 Predicted Plant Height: {prediction[0][0]:.2f} cm")

    st.metric(
        label="Predicted Height",
        value=f"{prediction[0][0]:.2f} cm"
    )