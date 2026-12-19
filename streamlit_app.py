
import os
import joblib
import numpy as np
import tensorflow as tf
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Stellar Classification ANN",
    page_icon="🌌",
    layout="wide"
)

@st.cache_resource
def load_files():
    model = tf.keras.models.load_model(
        os.path.join(BASE_DIR, "stellar_ann_model.keras")
    )
    imputer = joblib.load(os.path.join(BASE_DIR, "imputer.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))
    return model, imputer, scaler, encoder

st.title("🌌 Stellar Classification System")
st.write("Artificial Neural Network (ANN) powered astronomical object classification.")
st.divider()

try:
    model, imputer, scaler, encoder = load_files()

    st.subheader("Enter Astronomical Measurements")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            alpha = st.number_input("Alpha", value=120.5)
            delta = st.number_input("Delta", value=25.3)
            u = st.number_input("u", value=20.1)
            g = st.number_input("g", value=19.2)

        with col2:
            r = st.number_input("r", value=18.5)
            i = st.number_input("i", value=18.1)
            z = st.number_input("z", value=17.9)
            redshift = st.number_input("Redshift", value=0.05)

        submitted = st.form_submit_button(
            "🔍 Predict Stellar Class",
            use_container_width=True
        )

    if submitted:
        values = [
            alpha, delta, u, g, r, i, z, redshift
        ]

        input_data = np.array(values).reshape(1, -1)
        input_data = imputer.transform(input_data)
        input_data = scaler.transform(input_data)

        prediction = model.predict(input_data, verbose=0)

        predicted_index = np.argmax(prediction[0])
        predicted_class = encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = float(prediction[0][predicted_index]) * 100

        st.divider()
        st.subheader("Prediction Result")

        st.success(f"Predicted Class: {predicted_class}")
        st.metric("Prediction Confidence", f"{confidence:.2f}%")
        st.progress(float(confidence / 100))

except Exception as e:
    st.error(f"Application error: {e}")
