import streamlit as st

from src.ui.helpers import available_weights
from src.ui.resources import disclaimer, get_config, get_repo

cfg = get_config()

st.title("Intelligent Road Inspection and Damage Assessment")
st.caption("DSCS-453 Artificial Neural Network & Deep Learning · The Islamia University of Bahawalpur · "
           "Working title, pending instructor approval")

st.markdown(
    "This application detects visible road-surface damage in photographs and records inspections. "
    "It combines four techniques:"
)
c1, c2, c3, c4 = st.columns(4)
c1.markdown("**Digital image processing**  \nOpenCV operations such as contrast enhancement, edges, "
            "thresholds and morphology, in the *Image-processing lab*.")
c2.markdown("**Classical machine learning**  \nHOG features with a linear SVM that classifies image patches "
            "(a baseline, shown under *Model evaluation*).")
c3.markdown("**Deep learning**  \nA YOLO object detector, fine-tuned with PyTorch on the RDD2022 dataset.")
c4.markdown("**Computer vision**  \nDetects and draws boxes for four damage types, with confidence and counts.")

st.subheader("Damage categories")
st.table({"Code": [c.code for c in cfg.classes], "Category": [c.name for c in cfg.classes]})

st.subheader("Status")
weights = [w for w in available_weights(cfg) if not w.is_trial]
a, b = st.columns(2)
a.metric("Detector models available", len(weights))
b.metric("Saved inspections", get_repo().count())
if not weights:
    st.info("No trained detector is available yet. The image-processing lab and model-evaluation pages "
            "still work. Training runs separately (`scripts/train_detector.py`); the app never trains models.")

disclaimer()
