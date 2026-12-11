from pathlib import Path
import numpy as np
import streamlit as st
import joblib
from src.model import predict_demo_pattern

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/radiasense_demo.joblib"
st.set_page_config(page_title="RadiaSense", page_icon="🩻")
st.title("RadiaSense")
st.caption("Explainable-imaging concept demo using synthetic patterns only.")
st.error("Not a medical tool. It does not analyze X-rays or MRI scans and must not be used for diagnosis.")
if not MODEL.exists():
    st.warning("Model not found. Run: python train.py")
    st.stop()
model = joblib.load(MODEL)
pattern = st.selectbox("Choose a synthetic image pattern", ["Vertical band pattern", "Horizontal band pattern"])
img = np.random.default_rng(7).normal(0.35, 0.10, (16, 16))
if pattern == "Vertical band pattern":
    img[:, 6:10] += 0.35
    label = 0
else:
    for k in (3, 8, 13):
        img[k:k+2, :] += 0.35
    label = 1
img = np.clip(img, 0, 1)
st.image(img, clamp=True, caption="Artificial pattern preview", width=240)
if st.button("Classify demo pattern", type="primary"):
    prediction = predict_demo_pattern(model, img)
    st.success("Model output: " + ("Pattern A" if prediction == 0 else "Pattern B"))
    st.caption("The output labels are arbitrary synthetic classes, not health findings.")
