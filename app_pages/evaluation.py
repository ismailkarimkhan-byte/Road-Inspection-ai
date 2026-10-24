import streamlit as st

from src.ml.patches import BACKGROUND
from src.ui.helpers import latest_dir, load_json, per_class_table, yolo_results_summary
from src.ui.resources import class_codes, get_config

cfg = get_config()
st.title("Model evaluation")
st.markdown(
    "Results below are read from saved experiment files and are never typed in by hand. The two models solve "
    "**different tasks**: the HOG+SVM baseline classifies pre-cut patches, while YOLO must also find the "
    "damage. Their scores therefore **cannot be compared directly**."
)

st.header("Deep learning: YOLO detector")
runs = cfg.path("models") / "detector" / "runs"
run_dirs = sorted([d for d in runs.glob("*") if d.is_dir() and not d.name.startswith("trial")],
                  key=lambda d: d.stat().st_mtime, reverse=True) if runs.is_dir() else []
if not run_dirs:
    st.info("No detector training run is available yet.")
else:
    run = st.selectbox("Training run", run_dirs, format_func=lambda d: d.name)
    s = yolo_results_summary(run)
    final_eval = load_json(run / "test_evaluation.json")
    if s is None:
        st.info("This run has not completed an epoch yet.")
    else:
        st.caption(f"Validation-set metrics during training: {s['epochs_completed']} epoch(s) completed; "
                   f"best epoch {s['best_epoch']}. Validation data was used to choose the best epoch, so "
                   "the **test-set** evaluation below is the result to report.")
        c = st.columns(4)
        c[0].metric("Precision (val)", f"{s['precision']:.3f}")
        c[1].metric("Recall (val)", f"{s['recall']:.3f}")
        c[2].metric("mAP@50 (val)", f"{s['mAP50']:.3f}")
        c[3].metric("mAP@50–95 (val)", f"{s['mAP50_95']:.3f}")
        hist = s["history"].set_index("epoch")
        st.line_chart(hist[["metrics/mAP50(B)", "metrics/mAP50-95(B)"]])
    if final_eval:
        st.subheader("Test-set evaluation")
        st.json(final_eval, expanded=False)
    else:
        st.info("Test-set evaluation not yet run for this model.")
    for img in ("confusion_matrix_normalized.png", "PR_curve.png", "results.png"):
        if (run / img).is_file():
            st.image(str(run / img), caption=img)

st.header("Classical ML baseline: HOG + linear SVM")
svm_dir = latest_dir(cfg.path("models") / "hog_svm", "rdd_combined")
metrics = load_json(svm_dir / "metrics.json") if svm_dir else None
if not metrics:
    st.info("No HOG+SVM results found.")
else:
    t = metrics["test"]
    c = st.columns(3)
    c[0].metric("Macro-F1 (test)", f"{t['macro_f1']:.3f}")
    c[1].metric("Accuracy (test)", f"{t['accuracy']:.3f}")
    c[2].metric("Test patches", t["patches"])
    st.dataframe(per_class_table(metrics, [BACKGROUND, *class_codes()]), hide_index=True)
    st.caption(f"Run `{svm_dir.name}` · C = {metrics['best_C']} (chosen on validation macro-F1). "
               "Task: 5-way patch classification.")
    cm = svm_dir / "confusion_matrix.png"
    if cm.is_file():
        st.image(str(cm), width=520)
    pc = load_json(svm_dir / "per_country.json")
    if pc:
        st.subheader("Per-country F1 (test)")
        st.dataframe([{"Country": k, "Patches": v["patches"], "Accuracy": v["accuracy"],
                       **{c: v["per_class"][c]["f1"] for c in [BACKGROUND, *class_codes()]}}
                      for k, v in pc.items()], hide_index=True)
    err = svm_dir / "misclassified_test_patches.jpg"
    if err.is_file():
        st.image(str(err), caption="Random misclassified test patches (true > predicted)")
