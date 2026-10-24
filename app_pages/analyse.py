import hashlib

import streamlit as st

from src.detection.inference import ModelNotAvailableError
from src.inspection.service import analyse, save_inspection
from src.processing.image_io import ImageValidationError
from src.ui.helpers import available_weights, bgr_to_rgb, counts_table, detections_table
from src.ui.resources import (
    class_codes, class_names, disclaimer, get_config, get_detector, get_repo, inspections_dir,
)

cfg = get_config()
det_cfg, img_cfg = cfg.section("detection"), cfg.section("images")

st.title("Analyse a road image")
disclaimer()

options = available_weights(cfg)
if not options:
    st.error("No detector weights are available yet, so analysis is not possible. Train a model with "
             "`scripts/train_detector.py`, then copy its `best.pt` to `models/detector/best.pt`.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Detector model", options, format_func=lambda o: o.label)
    conf = st.slider("Confidence threshold", 0.05, 0.95, float(det_cfg["confidence_threshold"]), 0.05,
                     help="Boxes with a lower confidence are hidden. Lower = more boxes, more false alarms.")
    iou = st.slider("Overlap (IoU) threshold", 0.1, 0.9, float(det_cfg["iou_threshold"]), 0.05,
                    help="Overlapping boxes above this IoU are merged by non-maximum suppression.")

st.caption(f"Model: {choice.label} · change it and the thresholds in the sidebar")
if choice.is_trial:
    st.error("The selected model is a short timing-trial model (1 epoch on a small subset). "
             "Its predictions are not meaningful and must not be used for any conclusion.")

upload = st.file_uploader("Road photograph", type=[e.lstrip(".") for e in img_cfg["allowed_extensions"]],
                          help=f"JPG, PNG or BMP, up to {img_cfg['max_file_mb']} MB.")
if upload is None:
    st.info("Upload a road photograph to begin.")
    st.stop()

data = upload.getvalue()
try:
    detector = get_detector(choice.path)
except ModelNotAvailableError as exc:
    st.error(str(exc))
    st.stop()

key = (hashlib.sha256(data).hexdigest(), str(choice.path), conf, iou)
if st.session_state.get("analysis_key") != key:
    try:
        with st.spinner("Detecting damage…"):
            image, result, annotated = analyse(
                data, detector, conf, iou, max_bytes=int(img_cfg["max_file_mb"] * 1024 * 1024),
                max_side_px=img_cfg["max_side_px"])
    except ImageValidationError as exc:
        st.error(f"This file cannot be analysed: {exc}")
        st.stop()
    except Exception as exc:  # inference failure
        st.error(f"Detection failed: {exc}")
        st.stop()
    st.session_state.update(analysis_key=key, analysis=(image, result, annotated), saved_id=None)

image, result, annotated = st.session_state["analysis"]

left, right = st.columns(2)
left.image(bgr_to_rgb(image), caption=f"Original ({result.image_size[0]}×{result.image_size[1]} px)",
           use_container_width=True)
right.image(bgr_to_rgb(annotated), caption=f"Detections at confidence ≥ {conf:.2f}", use_container_width=True)

m1, m2, m3 = st.columns(3)
m1.metric("Detections", len(result.detections))
m2.metric("Inference time", f"{result.inference_ms:.0f} ms")
m3.metric("Device", result.model.device)
st.caption(f"Model version `{result.model.version}`")

if result.detections:
    st.subheader("Counts by category")
    counts = result.counts()
    st.dataframe(counts_table({c: counts.get(c, 0) for c in class_codes()}, class_names()), hide_index=True)
    st.subheader("Detections")
    st.dataframe(detections_table(result.detections), hide_index=True)
    st.caption("Box sizes are in pixels and do not give real-world dimensions. "
               "Confidence is a model score, not a calibrated probability.")
else:
    st.success("No damage was detected at this confidence threshold. This does not prove the road is undamaged; "
               "try a lower threshold or a clearer photograph.")

st.subheader("Save this inspection")
with st.form("save"):
    location = st.text_input("Location (optional)", max_chars=200)
    notes = st.text_area("Observations (optional, your own notes)", max_chars=2000)
    submitted = st.form_submit_button("Save inspection", type="primary",
                                      disabled=st.session_state.get("saved_id") is not None)
if submitted:
    iid = save_inspection(get_repo(), inspections_dir(), data, image, annotated, result,
                          original_filename=upload.name, location=location, notes=notes)
    st.session_state["saved_id"] = iid
if st.session_state.get("saved_id"):
    st.success(f"Saved as inspection #{st.session_state['saved_id']}. See *Saved inspections* or *Reports*.")
