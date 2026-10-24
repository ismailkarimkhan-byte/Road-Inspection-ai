import streamlit as st

from src.processing.image_io import ImageValidationError, decode_image
from src.processing.operations import OPERATIONS
from src.processing.pipeline import Step, edge_density, run_pipeline
from src.ui.helpers import bgr_to_rgb
from src.ui.resources import get_config

img_cfg = get_config().section("images")

st.title("Image-processing laboratory")
st.markdown(
    "Choose classical OpenCV operations and see what each one does to a road photograph. "
    "These operations are for **demonstration and analysis**. The damage detector uses the original "
    "image, and we make no claim that any of these steps improves detection."
)

upload = st.file_uploader("Road photograph", type=[e.lstrip(".") for e in img_cfg["allowed_extensions"]])
if upload is None:
    st.info("Upload a photograph to begin.")
    st.stop()
try:
    image = decode_image(upload.getvalue(), max_bytes=int(img_cfg["max_file_mb"] * 1024 * 1024),
                         max_side_px=img_cfg["max_side_px"])
except ImageValidationError as exc:
    st.error(f"This file cannot be used: {exc}")
    st.stop()

order = st.multiselect(
    "Operations (applied in the order selected)", list(OPERATIONS), default=["grayscale", "clahe", "gaussian_blur", "canny"],
    format_func=lambda k: OPERATIONS[k].title)

steps = []
for i, key in enumerate(order):
    op = OPERATIONS[key]
    with st.expander(f"{i + 1}. {op.title}", expanded=False):
        st.write(op.explanation)
        params = {}
        for p in op.params:
            wkey = f"{i}_{key}_{p.name}"
            if p.kind == "int":
                params[p.name] = st.slider(p.name, int(p.min), int(p.max), int(p.default), int(p.step or 1),
                                           help=p.help, key=wkey)
            elif p.kind == "float":
                params[p.name] = st.slider(p.name, float(p.min), float(p.max), float(p.default),
                                           float(p.step or 0.1), help=p.help, key=wkey)
            elif p.kind == "choice":
                params[p.name] = st.selectbox(p.name, p.choices, index=p.choices.index(p.default),
                                              help=p.help, key=wkey)
            elif p.kind == "bool":
                params[p.name] = st.checkbox(p.name, value=p.default, help=p.help, key=wkey)
        steps.append(Step(key, params))

if not steps:
    st.image(bgr_to_rgb(image), caption="Original", use_container_width=True)
    st.stop()

try:
    results = run_pipeline(image, steps)
except ValueError as exc:
    st.error(f"Invalid settings: {exc}")
    st.stop()

a, b = st.columns(2)
a.image(bgr_to_rgb(image), caption="Original", use_container_width=True)
b.image(bgr_to_rgb(results[-1].image), caption=f"After: {results[-1].title}", use_container_width=True)
if results[-1].image.ndim == 2:
    st.caption(f"White-pixel fraction of the final image: {edge_density(results[-1].image):.3f}. "
               "This is a descriptive statistic of the processed image, not a damage measurement.")

with st.expander("Show every intermediate step"):
    cols = st.columns(min(3, len(results)))
    for i, r in enumerate(results):
        cols[i % len(cols)].image(bgr_to_rgb(r.image), caption=f"{i + 1}. {r.title}", use_container_width=True)

st.info("Observed on real RDD2022 photos: edge detection and thresholding respond strongly to buildings, "
        "clouds, lane markings and text, often more than to faint cracks. This is why the project uses "
        "learned models for detection.")
