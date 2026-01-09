# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import os

st.set_page_config(page_title="Exploring the Cosmos 🚀", layout="wide")

# Cosmic theme
st.markdown("""
<style>
body {background: linear-gradient(135deg, #0b0c10, #1f2833, #66fcf1, #45a29e); background-size: 400% 400%; animation: gradientBG 15s ease infinite; color:white;}
@keyframes gradientBG {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
h1, h2, h3 {color:white;}
.stButton>button {background-color: #45a29e; color:white; border-radius:12px; padding:0.5em 1em;}
</style>
""", unsafe_allow_html=True)

st.title("🌌 Exploring the Cosmos")

# Sidebar
st.sidebar.header("Select Module")
module = st.sidebar.selectbox("Module", ["Exoplanet Prediction", "Galaxy Classification", "Asteroid Analysis"])

# Load models
exo_model = joblib.load("models/exoplanet_model.pkl")
asteroid_model = joblib.load("models/asteroid_model.pkl")
galaxy_model = load_model("models/galaxy_model.h5")

# ------------------ Exoplanet ------------------
if module == "Exoplanet Prediction":
    st.header("Exoplanet Prediction")
    pl_orbper = st.number_input("Orbital Period (days)", 0.1, 1000.0, 365.0)
    pl_rade = st.number_input("Planet Radius (Earth radii)", 0.1, 20.0, 1.0)
    pl_bmasse = st.number_input("Planet Mass (Earth masses)", 0.1, 100.0, 1.0)
    pl_eqt = st.number_input("Equilibrium Temperature (K)", 50, 1000, 288)
    if st.button("Predict"):
        pred = exo_model.predict([[pl_orbper, pl_rade, pl_bmasse, pl_eqt]])
        st.success("Habitable 🌱" if pred[0]==1 else "Not Habitable ❌")

# ------------------ Galaxy ------------------
elif module == "Galaxy Classification":
    st.header("Galaxy Classification")
    uploaded_file = st.file_uploader("Upload a galaxy image")
    if uploaded_file:
        img = Image.open(uploaded_file).resize((64,64))
        arr = img_to_array(img)/255.0
        arr = np.expand_dims(arr, axis=0)
        pred = galaxy_model.predict(arr)
        st.success(f"Predicted Galaxy Type: {['Spiral','Elliptical'][np.argmax(pred)]}")

# ------------------ Asteroid ------------------
elif module == "Asteroid Analysis":
    st.header("Asteroid Diameter Prediction")
    orbital_period = st.number_input("Orbital Period (days)", 100, 5000, 1000)
    semi_major_axis = st.number_input("Semi-major Axis (AU)", 0.1, 10.0, 1.0)
    eccentricity = st.number_input("Eccentricity", 0.0, 1.0, 0.05)
    if st.button("Predict"):
        pred = asteroid_model.predict([[orbital_period, semi_major_axis, eccentricity]])
        st.success(f"Predicted Diameter: {round(pred[0],2)} km")
