import streamlit as st

from src.inspection.limitations import limitations_markdown
from src.ui.helpers import available_weights, load_json
from src.ui.resources import get_config

cfg = get_config()
st.title("Model information and limitations")

st.header("Limitations: please read")
st.markdown(limitations_markdown())

st.header("Detector models")
opts = available_weights(cfg)
if not opts:
    st.info("No trained detector available yet.")
for o in opts:
    with st.expander(o.label):
        st.write(f"Path: `{o.path}`")
        info = load_json(o.path.parent.parent / "run_info.json")
        if info:
            st.json(info, expanded=False)

st.header("Data and licences")
st.markdown("""
- **Dataset:** RDD2022, the multi-national Road Damage Dataset (Arya et al., 2022), **CC BY 4.0**,
  DOI [10.6084/m9.figshare.21431547.v1](https://doi.org/10.6084/m9.figshare.21431547.v1).
  Used subsets: India, China (motorbike), United States. US images appear to be Google Street View captures.
- **Detector:** Ultralytics YOLO11n, pretrained on COCO, licence **AGPL-3.0**.
- **Libraries:** PyTorch, OpenCV, scikit-learn, scikit-image, Streamlit.
- Uploaded images are processed **locally** on this computer and are not sent to any external service.
""")
