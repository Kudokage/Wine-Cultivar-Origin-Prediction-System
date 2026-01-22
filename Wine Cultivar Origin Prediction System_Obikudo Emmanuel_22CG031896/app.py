import streamlit as st
import pickle
import numpy as np

# Load the saved model and scaler
with open('model/wine_cultivar_model.pkl', 'rb') as f:
    data_bundle = pickle.load(f)
    model = data_bundle['model']
    scaler = data_bundle['scaler']

st.set_page_config(page_title="Wine Origin Predictor")
st.title("🍷 Wine Cultivar Prediction System")
st.write("Input the chemical properties of the wine to predict its origin.")

# Create 2 columns for inputs
col1, col2 = st.columns(2)

with col1:
    alc = st.number_input("Alcohol", value=13.0)
    malic = st.number_input("Malic Acid", value=2.3)
    mag = st.number_input("Magnesium", value=100.0)

with col2:
    flav = st.number_input("Flavanoids", value=2.0)
    color = st.number_input("Color Intensity", value=5.0)
    proline = st.number_input("Proline", value=750.0)

if st.button("Predict Origin"):
    # 1. Scale inputs
    raw_data = np.array([[alc, malic, mag, flav, color, proline]])
    scaled_data = scaler.transform(raw_data)
    
    # 2. Predict
    prediction = model.predict(scaled_data)[0]
    
    # 3. Display Result
    st.balloons()
    st.success(f"### Predicted Origin: Cultivar {prediction + 1}")