import streamlit as st

from src.reports.report import detections_csv, html_report
from src.ui.resources import class_codes, class_names, get_repo

repo = get_repo()
st.title("Reports")

records = repo.list(limit=1000)
if not records:
    st.info("No saved inspections yet.")
    st.stop()

st.subheader("Inspection report")
sel = st.selectbox("Inspection", [r.id for r in records],
                   format_func=lambda i: next(f"#{r.id}: {r.created_at.replace('T', ' ')} · {r.location or 'no location'}"
                                              for r in records if r.id == i))
rec = repo.get(sel)
page = html_report(rec, class_codes(), class_names())
st.download_button("Download HTML report", page, file_name=f"inspection_{rec.id}.html", mime="text/html",
                   type="primary")
st.caption("The report is a single self-contained HTML file. Open it in a browser and use Print → Save as PDF "
           "if a PDF is needed.")
with st.expander("Preview"):
    st.components.v1.html(page, height=900, scrolling=True)

st.subheader("Export detections (CSV)")
st.download_button(f"Download CSV for all {len(records)} inspections", detections_csv(records),
                   file_name="inspections_detections.csv", mime="text/csv")
