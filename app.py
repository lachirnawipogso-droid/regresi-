# app.py
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Prediksi Profit", page_icon="💰", layout="centered")

MODEL_PATH = "model_regresi_terbaik.pkl"
WILAYAH = ["California", "Florida", "New York"]
FEATURES = ["R&D", "Administrasi", "Marketing", "Wilayah"]


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("💰 Prediksi Profit Perusahaan")
st.caption("Masukkan nilai pengeluaran dan wilayah untuk memprediksi profit.")

if model is None:
    st.error(f"File `{MODEL_PATH}` tidak ditemukan. "
             "Letakkan file model di folder yang sama dengan app.py.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    rnd = st.number_input("R&D Spend", min_value=0.0, value=100000.0,
                          step=1000.0, format="%.2f")
    admin = st.number_input("Administrasi", min_value=0.0, value=120000.0,
                            step=1000.0, format="%.2f")

with col2:
    marketing = st.number_input("Marketing", min_value=0.0, value=300000.0,
                                step=1000.0, format="%.2f")
    wilayah = st.selectbox("Wilayah", WILAYAH)

if st.button("Prediksi Profit", type="primary", use_container_width=True):
    X = pd.DataFrame([{
        "R&D": rnd,
        "Administrasi": admin,
        "Marketing": marketing,
        "Wilayah": wilayah,
    }], columns=FEATURES)

    try:
        pred = float(model.predict(X)[0])
        st.success("Prediksi berhasil")
        st.metric("Estimasi Profit", f"$ {pred:,.2f}")

        with st.expander("Lihat data input"):
            st.dataframe(X, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Gagal memprediksi: {e}")