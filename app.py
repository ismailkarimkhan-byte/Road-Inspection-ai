"""Streamlit entry point.

Run:  .venv\\Scripts\\python.exe -m streamlit run app.py
This app never trains models; training is done separately with scripts/train_detector.py.
"""

import streamlit as st

st.set_page_config(page_title="Road Inspection AI", page_icon="🛣️", layout="wide")

pages = st.navigation({
    "Project": [
        st.Page("app_pages/overview.py", title="Overview", icon="🏠", default=True),
    ],
    "Inspect": [
        st.Page("app_pages/analyse.py", title="Analyse road image", icon="🔍"),
        st.Page("app_pages/inspections.py", title="Saved inspections", icon="🗂️"),
        st.Page("app_pages/reports.py", title="Reports", icon="📄"),
    ],
    "Learn & evaluate": [
        st.Page("app_pages/processing_lab.py", title="Image-processing lab", icon="🧪"),
        st.Page("app_pages/evaluation.py", title="Model evaluation", icon="📊"),
        st.Page("app_pages/about.py", title="Model & limitations", icon="ℹ️"),
    ],
})
pages.run()
