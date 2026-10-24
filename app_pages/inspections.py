import datetime as dt
from pathlib import Path

import streamlit as st

from src.inspection.service import delete_inspection
from src.ui.helpers import counts_table, detections_table
from src.ui.resources import class_codes, class_names, disclaimer, get_repo, inspections_dir

repo = get_repo()
st.title("Saved inspections")

with st.sidebar:
    st.header("Filter")
    search = st.text_input("Search location, notes or file name")
    cls = st.selectbox("Contains category", ["Any"] + class_codes(),
                       format_func=lambda c: c if c == "Any" else f"{c} – {class_names()[c]}")
    use_dates = st.checkbox("Filter by date")
    d_from = d_to = None
    if use_dates:
        d_from = st.date_input("From", dt.date.today() - dt.timedelta(days=30))
        d_to = st.date_input("To", dt.date.today())

records = repo.list(search=search or None, class_code=None if cls == "Any" else cls,
                    date_from=d_from.isoformat() if d_from else None, date_to=d_to.isoformat() if d_to else None)
if not records:
    st.info("No inspections match. Save one from *Analyse road image*.")
    st.stop()

st.dataframe([{
    "ID": r.id, "Date": r.created_at.replace("T", " "), "Location": r.location or "—",
    "Detections": r.detection_count, "Categories": ", ".join(f"{k}×{v}" for k, v in sorted(r.counts().items())) or "none",
    "Model": r.model_version} for r in records], hide_index=True, use_container_width=True)

ids = [r.id for r in records]
sel = st.selectbox("Open inspection", ids, format_func=lambda i: f"#{i}")
rec = repo.get(sel)

st.subheader(f"Inspection #{rec.id}, {rec.created_at.replace('T', ' ')}")
disclaimer()
a, b = st.columns(2)
for col, path, cap in ((a, rec.image_path, "Original"), (b, rec.annotated_path, "Detections")):
    if path and Path(path).is_file():
        col.image(path, caption=cap, use_container_width=True)
    else:
        col.warning(f"{cap} image file is missing.")

st.markdown(f"**Model:** `{rec.model_version}` on {rec.device} · confidence ≥ {rec.confidence_threshold:.2f} · "
            f"IoU {rec.iou_threshold:.2f} · **Road age:** Unknown")
st.dataframe(counts_table({c: rec.counts().get(c, 0) for c in class_codes()}, class_names()), hide_index=True)
if rec.detections:
    st.dataframe(detections_table(rec.detections), hide_index=True)

with st.form("edit"):
    st.markdown("**Your details** (AI detections cannot be edited)")
    location = st.text_input("Location", rec.location or "", max_chars=200)
    notes = st.text_area("Observations", rec.notes or "", max_chars=2000)
    if st.form_submit_button("Save changes"):
        repo.update_details(rec.id, location.strip() or None, notes.strip() or None)
        st.success("Updated.")
        st.rerun()

with st.expander("Delete this inspection"):
    st.write("This permanently removes the record and its stored images.")
    confirm = st.checkbox(f"I want to delete inspection #{rec.id}")
    if st.button("Delete", type="primary", disabled=not confirm):
        delete_inspection(repo, rec.id, inspections_dir())
        st.success(f"Inspection #{rec.id} deleted.")
        st.rerun()
