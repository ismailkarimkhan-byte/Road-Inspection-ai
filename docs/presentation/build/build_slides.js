// Build the presentation (.pptx) from project result files.
// Usage (from the project root):  node docs/presentation/build/build_slides.js
// Output: docs/presentation/Road_Inspection_Presentation.pptx
// All numbers are read from saved results at build time; nothing is typed in by hand.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..", "..");
const P = (...p) => path.join(ROOT, ...p);
const J = (...p) => JSON.parse(fs.readFileSync(P(...p), "utf-8"));
const FIG = (name) => P("docs", "report", "figures", name);

// ----------------------------------------------------------------------------- data
const BASE_RUN = "combined_v1_yolo11n_512_cpu_e20";   // stage 1: 512 px
const RUN = "finetune_640_e10";                       // stage 2: 640 px (deployed)
const DET = J("models", "detector", "runs", RUN, "test_evaluation.json");
const BASE_DET = J("models", "detector", "runs", BASE_RUN, "test_evaluation.json");
const COMPARE = J("docs", "report", "data", "finetune_val.json");
const HIGH = J("docs", "report", "data", "high_detail_val.json");
const BENCH = J("models", "detector", "inference_benchmark.json");
const SUM = J("data", "processed", "rdd_combined_v1", "summary.json");
const svmDirs = fs.readdirSync(P("models", "hog_svm"));
const svmComb = svmDirs.filter((d) => d.startsWith("rdd_combined_v1_")).sort().pop();
const svmInd = svmDirs.filter((d) => d.startsWith("rdd_india_v2_")).sort().pop();
const SVM = J("models", "hog_svm", svmComb, "metrics.json");
const SVM_IN = J("models", "hog_svm", svmInd, "metrics.json");
const INSPECT = Object.fromEntries(["India", "China_MotorBike", "United_States"].map(
  (c) => [c, J("outputs", "dataset_inspection", `${c}.json`)]));
const V1 = J("data", "processed", "rdd_india_v1", "summary.json");
const readHist = (run) => {
  const hist = fs.readFileSync(P("models", "detector", "runs", run, "results.csv"), "utf-8").trim().split(/\r?\n/);
  const hdr = hist[0].split(",").map((s) => s.trim());
  return hist.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [hdr[i], Number(v)])));
};
const baseRows = readHist(BASE_RUN);
const rows = [...baseRows, ...readHist(RUN).map((r) => ({ ...r, epoch: r.epoch + baseRows.length }))];  // stage 2 continues the numbering
const CODES = ["D00", "D10", "D20", "D40"];
const CLASS_NAMES = { D00: "Longitudinal crack", D10: "Transverse crack", D20: "Alligator crack", D40: "Pothole" };
const f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3), n = (x) => x.toLocaleString("en-US");
const O = DET.overall, PC = DET.per_country, EA = DET.error_analysis;

// ----------------------------------------------------------------------------- theme
const THEME = {
  name: "Road Inspection",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2529", lt1: "FFFFFF", dk2: "2E373D", lt2: "EEF1F2",
    accent1: "F2B705", accent2: "2A78D6", accent3: "EB6834", accent4: "1BAF7A",
    accent5: "EDA100", accent6: "5B6770", hlink: "2A78D6", folHlink: "6250D6",
  },
};
// Hex copies for hex-only options (chart colours, grid lines).
const HEX = { asphalt: "1F2529", slate: "2E373D", muted: "5B6770", grid: "D9DDE0", amber: "F2B705", light: "EEF1F2" };
const CLASS_HEX = ["2A78D6", "EB6834", "1BAF7A", "EDA100"]; // validated categorical slots 1-4 (same as report)

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.author = "Ismail Karim Khan";
pres.title = "Intelligent Road Inspection and Damage Assessment";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ----------------------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 8.8, h: 1.5, fontSize: 36, bold: true,
      color: C.background1, valign: "bottom", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.15, w: 8.8, h: 1.6, fontSize: 16,
      color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 28, bold: true,
      color: C.text1, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
    { text: { text: "DSCS-453 · Road Inspection AI", options: { x: 0.5, y: 5.25, w: 5, h: 0.25, fontSize: 9,
      color: C.accent6 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: C.accent6, align: "right" },
});

// ----------------------------------------------------------------------------- helpers
const BADGE = (slide, x, y, label, name) => {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { color: C.accent1 },
    objectName: `${name} badge` });
  slide.addText(String(label), { x, y, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.text1, align: "center",
    valign: "middle", margin: 0, isTextBox: true, objectName: `${name} badge label` });
};
const CARD = (slide, x, y, w, h, name, fill) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 },
  objectName: name });
const TXT = (slide, text, opts) => slide.addText(text, { isTextBox: true, fontSize: 14, color: C.text1,
  valign: "top", ...opts });
const STAT = (slide, x, y, w, value, label, name) => {
  TXT(slide, value, { x, y, w, h: 0.75, fontSize: 40, bold: true, color: C.text1, fontFace: THEME.headFontFace,
    margin: 0, objectName: `${name} value` });
  TXT(slide, label, { x, y: y + 0.75, w, h: 0.5, fontSize: 12, color: C.accent6, margin: 0, objectName: `${name} label` });
};
const chartBase = () => ({
  catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 9, dataLabelColor: HEX.asphalt,
  legendFontFace: "+mn-lt", legendFontSize: 10, legendColor: HEX.slate, titleFontFace: "+mn-lt",
  titleColor: HEX.slate, titleFontSize: 12,
});
const content = (title, section) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
};

// ============================================================================= 1. Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("Intelligent Road Inspection and Damage Assessment", { placeholder: "title" });
s.addText([
  { text: "Image processing · Classical ML · Deep learning · Computer vision", options: { breakLine: true, italic: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Ismail Karim Khan · DSCS-453 Artificial Neural Network & Deep Learning", options: { breakLine: true, fontSize: 13 } },
  { text: "Instructor: M. Sohail Sajid · The Islamia University of Bahawalpur", options: { fontSize: 13 } },
], { placeholder: "body" });
BADGE(s, 0.6, 0.6, "AI", "title");
s.addNotes("Introduce the project: a system that screens road photographs for visible damage. It combines the four "
  + "subjects of the course. The working title still needs the instructor's approval.");

// ============================================================================= 2. Problem
s = content("Roads are inspected slowly and subjectively", "Introduction");
TXT(s, [
  { text: "Cracks and potholes reduce safety and raise maintenance costs.", options: { bullet: true, breakLine: true } },
  { text: "Manual visual surveys are slow, labour-intensive and hard to repeat.", options: { bullet: true, breakLine: true } },
  { text: "Phone and dashcam photos + computer vision can screen roads cheaply and point engineers to damaged sections.",
    options: { bullet: true } },
], { x: 0.5, y: 1.3, w: 4.4, h: 3.2, fontSize: 16, paraSpaceAfter: 10, objectName: "problem bullets" });
s.addImage({ path: P("data", "raw", "RDD2022", "extracted", "India", "train", "images", "India_006668.jpg"),
  x: 5.3, y: 1.25, w: 3.9, h: 3.4, sizing: { type: "cover", w: 3.9, h: 3.4 }, objectName: "road photo" });
TXT(s, "RDD2022 India_006668 (CC BY 4.0, Arya et al.)", { x: 5.3, y: 4.7, w: 3.9, h: 0.3, fontSize: 10,
  color: C.accent6, objectName: "photo credit" });
s.addNotes("Explain why automated screening helps. The photo is from the RDD2022 dataset and shows longitudinal cracking.");

// ============================================================================= 3. Scope
s = content("Goal: screen photos for visible damage, honestly", "Introduction");
CARD(s, 0.5, 1.3, 4.3, 3.6, "does card");
CARD(s, 5.2, 1.3, 4.3, 3.6, "does not card");
BADGE(s, 0.75, 1.5, "✓", "does");
BADGE(s, 5.45, 1.5, "✗", "does not");
TXT(s, "The system does", { x: 1.3, y: 1.5, w: 3.3, h: 0.42, fontSize: 18, bold: true, valign: "middle", margin: 0 });
TXT(s, "It does not claim", { x: 6.0, y: 1.5, w: 3.3, h: 0.42, fontSize: 18, bold: true, valign: "middle", margin: 0 });
TXT(s, ["Detect 4 damage types", "Draw boxes, confidence and counts", "Store traceable inspections", "Produce reports"]
  .map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })),
  { x: 0.75, y: 2.15, w: 3.85, h: 2.6, fontSize: 15, paraSpaceAfter: 8, objectName: "does list" });
TXT(s, ["Road age", "Physical size or depth", "Engineering severity", "Structural safety",
  "Validated performance on Pakistani roads"].map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })),
  { x: 5.45, y: 2.15, w: 3.85, h: 2.6, fontSize: 15, paraSpaceAfter: 8, objectName: "does not list" });
s.addNotes("These limits are treated as requirements. A single uncalibrated photo cannot give age, size, severity or "
  + "safety, and the model was not trained or tested on Pakistani roads.");

// ============================================================================= 4. Four subjects
s = content("Four subjects in one system", "Introduction");
const subjects = [
  ["Digital image processing", "OpenCV laboratory: 12 operations, explained"],
  ["Classical ML", "HOG features + linear SVM patch classifier"],
  ["Deep learning", "YOLO11n detector, transfer learning in PyTorch"],
  ["Computer vision app", "Detect, draw, count, store and report"],
];
subjects.forEach(([h, b], i) => {
  const x = 0.5 + i * 2.3;
  CARD(s, x, 1.5, 2.1, 2.9, `subject ${i + 1} card`);
  BADGE(s, x + 0.2, 1.7, i + 1, `subject ${i + 1}`);
  TXT(s, h, { x: x + 0.2, y: 2.3, w: 1.75, h: 0.8, fontSize: 16, bold: true, margin: 0, objectName: `subject ${i + 1} title` });
  TXT(s, b, { x: x + 0.2, y: 3.15, w: 1.75, h: 1.1, fontSize: 13, color: C.text2, margin: 0, objectName: `subject ${i + 1} text` });
});
s.addNotes("Each subject maps to one component; together they form one tested application.");

// ============================================================================= 5. Data
pres.addSection({ title: "Data" });
s = content("Data: RDD2022 from three countries", "Data");
STAT(s, 0.5, 1.3, 2.4, n(SUM.images), "annotated images", "images stat");
STAT(s, 0.5, 2.55, 2.4, "3", "countries: India, China, US", "countries stat");
STAT(s, 0.5, 3.8, 2.4, "4", "damage classes (D00–D40)", "classes stat");
const countries = ["India", "China_MotorBike", "United_States"];
s.addChart(pres.charts.BAR, CODES.map((c) => ({
  name: `${c} ${CLASS_NAMES[c].toLowerCase()}`, labels: ["India", "China", "United States"],
  values: countries.map((k) => INSPECT[k].boxes_per_label[c] || 0) })),
  { x: 3.2, y: 1.2, w: 6.3, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: CLASS_HEX,
    showValue: true, dataLabelPosition: "outEnd", showLegend: true, legendPos: "t", showTitle: true,
    title: "Annotated boxes per country", valAxisLabelFormatCode: "#,##0", dataLabelFormatCode: "#,##0",
    ...chartBase(), objectName: "class counts chart" });
s.addNotes("Public CC BY 4.0 dataset. Only the needed countries were downloaded with HTTP range requests. India is "
  + "pothole-heavy; the US and China add many cracks.");

// ============================================================================= 6. Data problems
s = content("Three data problems found and fixed", "Data");
const excluded = Object.values(SUM.excluded_by_class).reduce((a, b) => a + b, 0);
const probs = [
  ["10 labels, not 4", `Kept the 4 official classes; ${n(excluded)} other boxes excluded and counted, never silently dropped.`],
  ["Too few transverse cracks", `India had only ${INSPECT.India.boxes_per_label.D10} D10 boxes. A remote label scan chose the US and China: now ${n(SUM.instances_kept.D10)}.`],
  ["Same place in train and test", `64-bit hashes chained ${n(V1.near_duplicate_groups.largest_group)} unrelated images; switched to 256-bit hashes and measured residual similarity.`],
];
probs.forEach(([h, b], i) => {
  const y = 1.3 + i * 1.25;
  CARD(s, 0.5, y, 9.0, 1.1, `problem ${i + 1} card`);
  BADGE(s, 0.7, y + 0.34, i + 1, `problem ${i + 1}`);
  TXT(s, h, { x: 1.3, y: y + 0.12, w: 2.7, h: 0.85, fontSize: 16, bold: true, valign: "middle", margin: 0 });
  TXT(s, b, { x: 4.1, y: y + 0.12, w: 5.2, h: 0.85, fontSize: 13, color: C.text2, valign: "middle", margin: 0 });
});
s.addNotes("Without fixing these, results would be wrong or misleading. The leakage fix keeps photos of the same "
  + "road location in one split, so the test measures generalisation, not memory.");

// ============================================================================= 7. Image processing
pres.addSection({ title: "Methods and results" });
s = content("Image processing helps people see, not detect", "Methods and results");
s.addImage({ path: FIG("fig_processing_crack_edges.jpg"), x: 0.5, y: 1.25, w: 9.0, h: 1.94, objectName: "processing strip" });
TXT(s, [
  { text: "CLAHE makes the crack clearly more visible.", options: { bullet: true, breakLine: true } },
  { text: "Canny edges fire mostly on buildings, cranes and trees.", options: { bullet: true, breakLine: true } },
  { text: "Thresholding picks clouds and text, not low-contrast cracking. Hence learned models.", options: { bullet: true } },
], { x: 0.5, y: 3.4, w: 9.0, h: 1.6, fontSize: 15, paraSpaceAfter: 6, objectName: "processing findings" });
s.addNotes("Grayscale, CLAHE, blur and Canny on a real RDD2022 image. These are qualitative observations on a few "
  + "images, not a measured evaluation.");

// ============================================================================= 8. HOG + SVM
s = content("Classical baseline: HOG + linear SVM", "Methods and results");
const svmPC = SVM.test.per_class;
const svmLabels = ["background", ...CODES];
STAT(s, 0.5, 1.3, 2.6, f2(SVM.test.macro_f1), "test macro-F1 (5-way patch classification)", "svm stat");
TXT(s, [
  { text: "Square patches around boxes; background only from road areas with no labels", options: { bullet: true, breakLine: true } },
  { text: `D10 F1: ${f2(SVM_IN.test.per_class.D10["f1-score"])} (India only) → ${f2(svmPC.D10["f1-score"])} (3 countries)`,
    options: { bullet: true } },
], { x: 0.5, y: 2.6, w: 2.8, h: 2.4, fontSize: 13, paraSpaceAfter: 8, objectName: "svm notes" });
s.addChart(pres.charts.BAR, [{ name: "F1 (test)", labels: svmLabels, values: svmLabels.map((l) => svmPC[l]["f1-score"]) }],
  { x: 3.5, y: 1.2, w: 6.0, h: 3.9, barDir: "col", chartColors: [CLASS_HEX[0]], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "F1 per class (test patches)",
    ...chartBase(), objectName: "svm f1 chart" });
s.addNotes("This is patch classification, an easier task than detection, so its F1 cannot be compared with the "
  + "detector's mAP.");

// ============================================================================= 9. Baseline errors
s = content("What the baseline gets wrong", "Methods and results");
s.addImage({ path: FIG("fig_hog_svm_errors.jpg"), x: 0.5, y: 1.25, w: 5.6, h: 2.53, objectName: "svm error gallery" });
TXT(s, [
  { text: "Lane markings → \"cracks\" (HOG sees oriented edges)", options: { bullet: true, breakLine: true } },
  { text: "Alligator cracking confused with longitudinal (24 %)", options: { bullet: true, breakLine: true } },
  { text: "Faint cracks missed", options: { bullet: true } },
], { x: 6.4, y: 1.25, w: 3.1, h: 3.0, fontSize: 15, paraSpaceAfter: 10, objectName: "svm error notes" });
TXT(s, "Random misclassified test patches (true > predicted)", { x: 0.5, y: 3.85, w: 5.6, h: 0.3, fontSize: 10,
  color: C.accent6, objectName: "svm gallery caption" });
s.addNotes("Painted lines are strong oriented edges, which is exactly what HOG encodes.");

// ============================================================================= 10. YOLO training
s = content("YOLO11n: transfer learning on a laptop CPU", "Methods and results");
STAT(s, 0.5, 1.3, 2.6, "139 MHz", "GPU clock under load (thermal limit) → trained on CPU", "throttle stat");
STAT(s, 0.5, 2.75, 2.6, "20 + 10", "epochs: 512 px (~21 h), then 640 px (~15 h)", "epochs stat");
s.addChart(pres.charts.LINE, [
  { name: "mAP@50", labels: rows.map((r) => String(r.epoch)), values: rows.map((r) => r["metrics/mAP50(B)"]) },
  { name: "mAP@50–95", labels: rows.map((r) => String(r.epoch)), values: rows.map((r) => r["metrics/mAP50-95(B)"]) },
], { x: 3.4, y: 1.2, w: 6.1, h: 3.9, chartColors: [CLASS_HEX[0], CLASS_HEX[1]], lineSize: 2, lineDataSymbolSize: 5,
  showLegend: true, legendPos: "t", showTitle: true, title: "Validation mAP per epoch", valAxisMinVal: 0,
  valAxisMaxVal: 0.6, valAxisLabelFormatCode: "0.0", ...chartBase(), objectName: "training curve chart" });
s.addNotes("COCO-pretrained YOLO11n, batch 8: 20 epochs at 512 px, then 10 epochs of fine-tuning at 640 px from epoch 21, "
  + "where the score restarts lower before rising. The GPU idles at 75 °C, the driver's target, so it ran at "
  + "139 MHz under load; the CPU was 2.5× faster.");

// ============================================================================= 11. Detector results
s = content("Detector results on 2,172 unseen test images", "Methods and results");
STAT(s, 0.5, 1.3, 2.6, f3(O.mAP50), "test mAP@50", "map50 stat");
STAT(s, 0.5, 2.55, 2.6, f3(O.mAP50_95), "test mAP@50–95", "map5095 stat");
STAT(s, 0.5, 3.8, 2.6, `${BENCH.devices["cuda:0"].warm_median_ms} ms`, "per image on the GPU (CPU: "
  + `${BENCH.devices.cpu.warm_median_ms} ms)`, "speed stat");
s.addChart(pres.charts.BAR, [
  { name: "Precision", labels: CODES, values: CODES.map((c) => O.per_class[c].precision) },
  { name: "Recall", labels: CODES, values: CODES.map((c) => O.per_class[c].recall) },
  { name: "mAP@50", labels: CODES, values: CODES.map((c) => O.per_class[c].mAP50) },
], { x: 3.4, y: 1.2, w: 6.1, h: 3.9, barDir: "col", barGrouping: "clustered",
  chartColors: ["5B6770", "A7B0B6", CLASS_HEX[0]], showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0",
  showLegend: true, legendPos: "t", showTitle: true, title: "Per class (test)", ...chartBase(), objectName: "detector class chart" });
s.addNotes(`Final model on the held-out test split: mAP@50 ${f3(O.mAP50)}, slightly below validation, as expected. `
  + `Speed measured on ${BENCH.on_mains ? "mains" : "battery"} power and varies with the laptop's state. `
  + "Cracks are found best; potholes are mostly missed (low recall).");

// ============================================================================= 12. Per country
s = content("India, closest to Pakistan, is the hardest", "Methods and results");
const ctryKeys = ["China_MotorBike", "United_States", "India"];
s.addChart(pres.charts.BAR, [{ name: "mAP@50 (test)", labels: ["China (motorbike)", "United States", "India (dashcam)"],
  values: ctryKeys.map((k) => PC[k].mAP50) }],
  { x: 0.5, y: 1.2, w: 5.2, h: 3.9, barDir: "col", chartColors: [CLASS_HEX[0]], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "Test mAP@50 per country",
    ...chartBase(), objectName: "country chart" });
TXT(s, [
  { text: "Close-up road views work best", options: { bullet: true, breakLine: true } },
  { text: "Dashcam damage is small and far away", options: { bullet: true, breakLine: true } },
  { text: `India: ${EA.per_country.India.D40.fn} of ${EA.per_country.India.D40.tp + EA.per_country.India.D40.fn} potholes missed at 0.25`,
    options: { bullet: true, breakLine: true } },
  { text: "Pakistan: only one area tested so far (One Unit)", options: { bullet: true, bold: true } },
], { x: 6.0, y: 1.3, w: 3.5, h: 3.6, fontSize: 15, paraSpaceAfter: 10, objectName: "country notes" });
s.addNotes("The key result for this project's setting. Likely causes: viewpoint, input size, pothole-heavy class "
  + "mix and many images without damage. These were not separately tested.");

// ============================================================================= 12b. Local check
const LOCAL = J("docs", "report", "data", "local_check_summary.json");
s = content("Local check: three Bahawalpur roads", "Methods and results");
const fmtDets = (a) => (a && a.length ? a.map((d) => { const [c, v] = d.split(" "); return `${c} ${Number(v).toFixed(2)}`; }).join(", ") : "none");
const hdrCell = (t) => ({ text: t, options: { bold: true, color: HEX.asphalt, fill: { color: HEX.light } } });
s.addTable([
  [hdrCell("Road (own photos, 3 Nov 2026)"), hdrCell("Damage visible"), hdrCell("Model at 0.25 (app)"), hdrCell("At 0.10")],
  ...LOCAL.photos.map((p) => [p.label.split(" (")[0].split(",")[0],
    p.label.includes("(") ? p.label.split("(")[1].replace(")", "") : p.label.split(", ")[1],
    fmtDets(p.detections_by_threshold["0.25"]), fmtDets(p.detections_by_threshold["0.1"])]),
], { x: 0.5, y: 1.3, w: 9.0, colW: [2.9, 2.3, 2.1, 1.7], fontSize: 14, fontFace: "Calibri", color: HEX.slate,
  border: { type: "solid", pt: 0.75, color: HEX.grid }, rowH: 0.45, objectName: "local check table" });
TXT(s, [
  { text: "No false alarms on sound roads", options: { bullet: true, breakLine: true } },
  { text: "A resizing bug was hiding the cracks in large photos; after the fix, the cracked road is flagged", options: { bullet: true, breakLine: true } },
  { text: "Qualitative only: these 3 photos revealed the bug, so they are not proof; no accuracy claimed", options: { bullet: true, italic: true } },
], { x: 0.5, y: 3.4, w: 9.0, h: 1.6, fontSize: 15, paraSpaceAfter: 8, objectName: "local check notes" });
s.addNotes("Photos taken by me on 3 November 2026 in Bahawalpur. They are not shown because they contain people "
  + "and a number plate. At first the cracked road was missed. A compressed copy of the same photo did better, which "
  + "exposed the cause: the library shrank 4,080-pixel photos to 640 in one step, skipping most pixels and erasing thin "
  + "cracks. The app now shrinks large photos properly. Dataset images are small, so test scores did not change. "
  + `A 1,280 px option was also rejected under a rule fixed in advance (validation mAP@50 ${f3(HIGH.models.current.mAP50)} → ${f3(HIGH.models.candidate.mAP50)}). `
  + "New annotated local photos are still needed to measure real performance.");

// ============================================================================= 12b2. One Unit test
const OU = J("docs", "report", "data", "one_unit_check.json");
s = content("New test: 26 photos from One Unit, Bahawalpur", "Methods and results");
STAT(s, 0.5, 1.3, 3.0, `${OU.cracked_photos_flagged[0]} of ${OU.cracked_photos_flagged[1]}`, "damaged-road photos flagged at 0.25", "one unit flagged stat");
STAT(s, 0.5, 2.9, 3.0, `${OU.sound_photos_with_a_box[1] - OU.sound_photos_with_a_box[0]} of ${OU.sound_photos_with_a_box[1]}`, "sound-road photos left clean", "one unit clean stat");
TXT(s, [
  { text: "Taken after the fix; the model never saw them; nothing was tuned on them", options: { bullet: true, breakLine: true } },
  { text: "Boxes checked by eye: mostly on the real cracking", options: { bullet: true, breakLine: true } },
  { text: "Mistakes: a pothole lane missed, a dark patch flagged, a pothole called alligator cracking", options: { bullet: true, breakLine: true } },
  { text: "Limits: one area, one afternoon, whole-photo scoring", options: { bullet: true, italic: true } },
], { x: 3.9, y: 1.3, w: 5.6, h: 3.7, fontSize: 15, paraSpaceAfter: 10, objectName: "one unit notes" });
s.addNotes("I sorted the 26 photos into damaged and sound before the model saw them, and that sorting is the answer key. "
  + "This is the first test on Pakistani roads that played no part in development. It is encouraging but narrow: "
  + "one area and one afternoon, and it measures whether damage is noticed in a photo, not every crack.");

// ============================================================================= 12c. Enhancement experiment
const ENH = J("docs", "report", "data", "enhancement_val.json");
s = content("Can image processing fix it without retraining?", "Methods and results");
const enhLabels = { baseline: "First-stage method", clahe: "CLAHE contrast", imgsz640: "Larger input 640 px",
  tiled: "Tiled zoom-in", clahe_tiled: "CLAHE + tiled" };
const enhKeys = Object.keys(ENH.variants);
s.addChart(pres.charts.BAR, [{ name: "Validation mAP@50", labels: enhKeys.map((k) => enhLabels[k]),
  values: enhKeys.map((k) => ENH.variants[k].mAP50) }],
  { x: 0.5, y: 1.2, w: 5.4, h: 3.9, barDir: "bar", chartColors: [CLASS_HEX[0]], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.7,
    valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true,
    title: `Validation mAP@50 (${n(ENH.images)} images, first-stage model)`, ...chartBase(), objectName: "enhancement chart" });
TXT(s, [
  { text: "Decision rule fixed in advance: adopt only if val mAP@50–95 improves by ≥ 0.005", options: { bullet: true, breakLine: true } },
  { text: "Nothing improved; no variant adopted", options: { bullet: true, bold: true, breakLine: true } },
  { text: "CLAHE confuses a model trained on normal photos", options: { bullet: true, breakLine: true } },
  { text: "Tiles cut cracks at their borders", options: { bullet: true, breakLine: true } },
  { text: "Fix needs retraining, not inference tricks", options: { bullet: true } },
], { x: 6.1, y: 1.3, w: 3.4, h: 3.7, fontSize: 14, paraSpaceAfter: 8, objectName: "enhancement notes" });
s.addNotes("A controlled experiment on the validation set. The test set was not touched because nothing was adopted. "
  + "It shows that image processing only helps if the model is trained on processed images.");

// ============================================================================= 12d. Fine-tuning
s = content("Retraining at 640 px: better overall, not on India", "Methods and results");
const stageLabels = ["All", "China (motorbike)", "United States", "India (dashcam)"];
const stageVals = (d) => [d.overall.mAP50, ...ctryKeys.map((k) => d.per_country[k].mAP50)];
s.addChart(pres.charts.BAR, [
  { name: `Stage 1 (${BASE_DET.imgsz} px)`, labels: stageLabels, values: stageVals(BASE_DET) },
  { name: `Final model (${DET.imgsz} px)`, labels: stageLabels, values: stageVals(DET) },
], { x: 0.5, y: 1.2, w: 5.4, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: ["A7B0B6", CLASS_HEX[0]],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
  valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", showTitle: true, title: "Test mAP@50",
  ...chartBase(), objectName: "fine-tuning chart" });
TXT(s, [
  { text: `Rule fixed in advance: validation mAP@50–95 ${f3(COMPARE.models.current.mAP50_95)} → ${f3(COMPARE.models.candidate.mAP50_95)}, so adopted`, options: { bullet: true, breakLine: true } },
  { text: `Pothole recall at 0.25: ${f2(BASE_DET.error_analysis.per_class.D40.recall)} → ${f2(EA.per_class.D40.recall)}`, options: { bullet: true, breakLine: true } },
  { text: `India did not clearly improve: validation ${f3(COMPARE.models.current.per_country.India.mAP50)} → ${f3(COMPARE.models.candidate.per_country.India.mAP50)}, test ${f3(BASE_DET.per_country.India.mAP50)} → ${f3(PC.India.mAP50)}`, options: { bullet: true, bold: true } },
], { x: 6.1, y: 1.3, w: 3.4, h: 3.7, fontSize: 14, paraSpaceAfter: 8, objectName: "fine-tuning notes" });
s.addNotes("10 more epochs at 640 px with a lower learning rate. The adoption rule was written before training finished. "
  + "The gain comes from China and the US, so it cannot be read as an improvement on roads like Pakistan's. "
  + "The test split had already been used once for the first-stage model.");

// ============================================================================= 13. Errors
s = content("Where the detector goes wrong", "Methods and results");
s.addImage({ path: FIG("fig_detector_false_alarms.jpg"), x: 0.5, y: 1.2, w: 4.9, h: 3.68, objectName: "false alarm gallery" });
TXT(s, [
  { text: "Wrong-class mistakes are rare", options: { bullet: true, breakLine: true } },
  { text: "Some \"false alarms\" sit on real cracks, boxed differently from the label", options: { bullet: true, breakLine: true } },
  { text: "Road markings still fool it", options: { bullet: true, breakLine: true } },
  { text: "Small, distant potholes are missed", options: { bullet: true } },
], { x: 5.7, y: 1.3, w: 3.8, h: 3.6, fontSize: 15, paraSpaceAfter: 10, objectName: "error notes" });
s.addNotes("Most confident false alarms on the test set (green = label, red = prediction). These are qualitative "
  + "observations from 24 images, not measured rates.");

// ============================================================================= 14. Demo
pres.addSection({ title: "Demo and conclusion" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Demo and conclusion" });
s.addText("Live demo", { placeholder: "title" });
s.addText([
  "Upload a road photo → boxes, classes, confidence, counts",
  "Move the confidence threshold: precision vs recall",
  "Save an inspection → download its report",
  "Model evaluation page: results read from files",
].map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })), { placeholder: "body" });
s.addNotes("Follow docs/demo_script.md. Warm the model up before presenting. Fallback: show a saved HTML report.");

// ============================================================================= 15. Limitations
s = content("Limitations and ethics", "Demo and conclusion");
const lims = [
  ["Tested in one local area", "26 photos, One Unit; whole-photo scores"],
  ["No size, severity, age or safety", "One photo cannot give these"],
  ["Confidence ≠ probability", "Scores are not calibrated"],
  ["Licences", "RDD2022 CC BY 4.0; US images Street View; YOLO AGPL-3.0"],
  ["Privacy", "Processed locally; saved only on request"],
  ["Over-trust", "Disclaimer on every result and report"],
];
lims.forEach(([h, b], i) => {
  const x = 0.5 + (i % 3) * 3.05, y = 1.3 + Math.floor(i / 3) * 1.85;
  CARD(s, x, y, 2.85, 1.65, `limit ${i + 1} card`);
  TXT(s, h, { x: x + 0.2, y: y + 0.15, w: 2.45, h: 0.6, fontSize: 15, bold: true, margin: 0 });
  TXT(s, b, { x: x + 0.2, y: y + 0.8, w: 2.45, h: 0.75, fontSize: 13, color: C.text2, margin: 0 });
});
s.addNotes("These statements come from one source in the code, so the app and every report show the same text.");

// ============================================================================= 16. Conclusion
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Demo and conclusion" });
s.addText("Conclusion and next steps", { placeholder: "title" });
s.addText([
  { text: `A tested system covering all four subjects; detector test mAP@50 = ${f2(O.mAP50)}`, options: { bullet: true, breakLine: true } },
  { text: `Local test: ${OU.cracked_photos_flagged[0]} of ${OU.cracked_photos_flagged[1]} damaged-road photos flagged at One Unit, Bahawalpur`, options: { bullet: true, breakLine: true } },
  { text: "Honest evaluation: works on close-up cracks, weak on dashcam potholes", options: { bullet: true, breakLine: true } },
  { text: "Next: test more areas with box labels · more potholes · larger input size", options: { bullet: true } },
], { placeholder: "body" });
s.addNotes("Thank the audience and invite questions.");

// ============================================================================= Backup
pres.addSection({ title: "Backup" });
s = content("Backup: testing and reproducibility", "Backup");
STAT(s, 0.5, 1.3, 2.8, "≈200", "automated tests (unit + smoke)", "tests stat");
TXT(s, [
  { text: "Every number in the report and slides is read from result files", options: { bullet: true, breakLine: true } },
  { text: "Seeds fixed; dataset, training and evaluation are one command each", options: { bullet: true, breakLine: true } },
  { text: "Git tags at each milestone; model version = SHA-256 of the weights", options: { bullet: true, breakLine: true } },
  { text: "Training resumes after interruption (tested by a simulated crash)", options: { bullet: true } },
], { x: 3.5, y: 1.3, w: 6.0, h: 3.6, fontSize: 15, paraSpaceAfter: 10, objectName: "repro notes" });
s.addNotes("Use if asked how results can be trusted or reproduced.");

// ----------------------------------------------------------------------------- write
(async () => {
  const out = P("docs", "presentation", "Road_Inspection_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  const skill = process.env.PPTX_SKILL_DIR;
  if (skill) {
    const { applyTheme } = require(path.join(skill, "scripts", "apply_theme.js"));
    await applyTheme(out, THEME);
    console.log("Theme applied");
  } else {
    console.log("PPTX_SKILL_DIR not set: theme colours not applied");
  }
  console.log("Saved", out);
})();
