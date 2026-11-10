// Build three subject presentations (Digital Image Processing, Machine Learning, Deep Learning) from result files.
// Usage (from the project root):
//   set NODE_PATH=docs\presentation\build\node_modules & set PPTX_SKILL_DIR=<pptx skill folder>
//   node docs\presentation\build\build_subject_slides.js
// Output: docs/presentation/subjects/{1_Digital_Image_Processing,2_Machine_Learning,3_Deep_Learning}.pptx
// Reads results only; it never changes the report, the main deck, the data or the model.
// The student's own road photos are never placed on a slide (they show people and number plates).

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..", "..");
const P = (...p) => path.join(ROOT, ...p);
const J = (...p) => JSON.parse(fs.readFileSync(P(...p), "utf-8"));
const FIG = (name) => P("docs", "report", "figures", name);
const SFIG = (name) => P("docs", "presentation", "subjects", "figures", name);
const OUT = P("docs", "presentation", "subjects");

// ----------------------------------------------------------------------------- data (read-only)
const BASE_RUN = "combined_v1_yolo11n_512_cpu_e20", RUN = "finetune_640_e10";
const DET = J("models", "detector", "runs", RUN, "test_evaluation.json");
const BASE_DET = J("models", "detector", "runs", BASE_RUN, "test_evaluation.json");
const COMPARE = J("docs", "report", "data", "finetune_val.json");
const HIGH = J("docs", "report", "data", "high_detail_val.json");
const ENH = J("docs", "report", "data", "enhancement_val.json");
const OU = J("docs", "report", "data", "one_unit_check.json");
const BENCH = J("models", "detector", "inference_benchmark.json");
const DEPLOYED = J("models", "detector", "deployed.json");
const SUM = J("data", "processed", "rdd_combined_v1", "summary.json");
const V1 = J("data", "processed", "rdd_india_v1", "summary.json");
const svmDirs = fs.readdirSync(P("models", "hog_svm"));
const SVM_DIR = svmDirs.filter((d) => d.startsWith("rdd_combined_v1_")).sort().pop();
const SVM = J("models", "hog_svm", SVM_DIR, "metrics.json");
const SVM_PC = J("models", "hog_svm", SVM_DIR, "per_country.json");
const SVM_IN = J("models", "hog_svm", svmDirs.filter((d) => d.startsWith("rdd_india_v2_")).sort().pop(), "metrics.json");
const INSPECT = Object.fromEntries(["India", "China_MotorBike", "United_States"].map(
  (c) => [c, J("outputs", "dataset_inspection", `${c}.json`)]));
const readHist = (run) => {
  const lines = fs.readFileSync(P("models", "detector", "runs", run, "results.csv"), "utf-8").trim().split(/\r?\n/);
  const hdr = lines[0].split(",").map((s) => s.trim());
  return lines.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [hdr[i], Number(v)])));
};
const H1 = readHist(BASE_RUN), H2 = readHist(RUN);
const HIST = [...H1, ...H2.map((r) => ({ ...r, epoch: r.epoch + H1.length }))];
const ARGS1 = fs.readFileSync(P("models", "detector", "runs", BASE_RUN, "args.yaml"), "utf-8");
const ARGS2 = fs.readFileSync(P("models", "detector", "runs", RUN, "args.yaml"), "utf-8");
const yamlVal = (txt, key) => (txt.match(new RegExp(`^${key}:\\s*(.+)$`, "m")) || [])[1];

const CODES = ["D00", "D10", "D20", "D40"];
const NAMES = { D00: "Longitudinal crack", D10: "Transverse crack", D20: "Alligator crack", D40: "Pothole" };
const f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3), n = (x) => x.toLocaleString("en-US");
const pct = (x) => `${Math.round(x * 100)}%`;
const O = DET.overall, PC = DET.per_country, EA = DET.error_analysis;
const HP = SVM.patch_summary.settings.hog;
const HOG_LEN = ((HP.size / HP.pixels_per_cell - HP.cells_per_block + 1) ** 2) * HP.cells_per_block ** 2 * HP.orientations;
const CM = SVM.test.confusion_matrix;
const cmRow = (label) => CM.matrix[CM.labels.indexOf(label)];
const cmShare = (from, to) => cmRow(from)[CM.labels.indexOf(to)] / cmRow(from).reduce((a, b) => a + b, 0);
const PATCHES = SVM.patch_summary.per_split;
const sumVals = (o) => Object.values(o).reduce((a, b) => a + b, 0);
const OUF = OU.cracked_photos_flagged, OUS = OU.sound_photos_with_a_box;

// ----------------------------------------------------------------------------- shared look (same theme as the main deck)
const THEME = {
  name: "Road Inspection", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2529", lt1: "FFFFFF", dk2: "2E373D", lt2: "EEF1F2", accent1: "F2B705", accent2: "2A78D6",
    accent3: "EB6834", accent4: "1BAF7A", accent5: "EDA100", accent6: "5B6770", hlink: "2A78D6", folHlink: "6250D6" },
};
const HEX = { asphalt: "1F2529", slate: "2E373D", muted: "5B6770", grid: "D9DDE0", amber: "F2B705", light: "EEF1F2" };
const CLASS_HEX = ["2A78D6", "EB6834", "1BAF7A", "EDA100"];

function newDeck(subject) {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.author = "Ismail Karim Khan";
  pres.title = `Road Inspection AI: ${subject}`;
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  pres.defineSlideMaster({
    title: "DARK", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.3, w: 8.8, h: 1.7, fontSize: 34, bold: true,
        color: C.background1, valign: "bottom", fontFace: THEME.headFontFace }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.15, w: 8.8, h: 1.9, fontSize: 16,
        color: C.background2, valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 }, margin: [0.5, 0.5, 0.5, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 26, bold: true,
        color: C.text1, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
      { text: { text: `Road Inspection AI · ${subject}`, options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: C.accent6 } } },
    ],
    slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: C.accent6, align: "right" },
  });
  const d = { pres, C };
  d.BADGE = (s, x, y, label, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `${name} badge` });
    s.addText(String(label), { x, y, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.text1, align: "center",
      valign: "middle", margin: 0, isTextBox: true, objectName: `${name} badge label` });
  };
  d.CARD = (s, x, y, w, h, name, fill) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, objectName: name });
  d.TXT = (s, text, opts) => s.addText(text, { isTextBox: true, fontSize: 14, color: C.text1, valign: "top", ...opts });
  d.STAT = (s, x, y, w, value, label, name) => {
    d.TXT(s, value, { x, y, w, h: 0.75, fontSize: 38, bold: true, fontFace: THEME.headFontFace, margin: 0, objectName: `${name} value` });
    d.TXT(s, label, { x, y: y + 0.75, w, h: 0.5, fontSize: 12, color: C.accent6, margin: 0, objectName: `${name} label` });
  };
  d.BULLETS = (s, items, opts) => d.TXT(s, items.map((t, i, a) => ({
    text: typeof t === "string" ? t : t.text,
    options: { bullet: true, breakLine: i < a.length - 1, ...(typeof t === "string" ? {} : t.options) } })),
  { fontSize: 15, paraSpaceAfter: 8, ...opts });
  d.chartBase = () => ({
    catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
    dataLabelFontFace: "+mn-lt", dataLabelFontSize: 9, dataLabelColor: HEX.asphalt, legendFontFace: "+mn-lt",
    legendFontSize: 10, legendColor: HEX.slate, titleFontFace: "+mn-lt", titleColor: HEX.slate, titleFontSize: 12 });
  d.content = (title, section) => {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  };
  d.dark = (title, body, section) => {
    pres.addSection({ title: section });
    const s = pres.addSlide({ masterName: "DARK", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    s.addText(body, { placeholder: "body" });
    return s;
  };
  d.cards = (s, items, y = 1.35, h = 3.4) => {
    const w = (9.0 - 0.25 * (items.length - 1)) / items.length;
    items.forEach(([head, body], i) => {
      const x = 0.5 + i * (w + 0.25);
      d.CARD(s, x, y, w, h, `card ${i + 1}`);
      d.BADGE(s, x + 0.2, y + 0.2, i + 1, `card ${i + 1}`);
      d.TXT(s, head, { x: x + 0.2, y: y + 0.75, w: w - 0.4, h: 0.75, fontSize: 16, bold: true, margin: 0, objectName: `card ${i + 1} title` });
      d.TXT(s, body, { x: x + 0.2, y: y + 1.5, w: w - 0.4, h: h - 1.65, fontSize: 13, color: C.text2, margin: 0, objectName: `card ${i + 1} text` });
    });
  };
  d.table = (s, rows, opts) => {
    const head = (t) => ({ text: t, options: { bold: true, color: HEX.asphalt, fill: { color: HEX.light } } });
    s.addTable([rows[0].map(head), ...rows.slice(1)], { x: 0.5, y: 1.3, w: 9.0, fontSize: 13, fontFace: "Calibri",
      color: HEX.slate, border: { type: "solid", pt: 0.75, color: HEX.grid }, rowH: 0.38, valign: "middle", ...opts });
  };
  return d;
}

// Shared opening slides: title, and where this subject sits in the whole project.
function opening(d, subject, title, subtitle, focus, focusNote) {
  d.pres.addSection({ title: "Introduction" });
  const s = d.pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
  s.addText(title, { placeholder: "title" });
  s.addText([
    { text: subtitle, options: { breakLine: true, italic: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Ismail Karim Khan · Data Science, The Islamia University of Bahawalpur", options: { fontSize: 13 } },
  ], { placeholder: "body" });
  d.BADGE(s, 0.6, 0.6, "AI", "title");
  s.addNotes(`This presentation explains how my road-inspection project uses ${subject.toLowerCase()}. The project takes a `
    + "photograph of a road and finds visible damage: cracks and potholes. It draws a box around each one, says what type "
    + "it is and how confident the model is, and saves the result as an inspection record with a report. "
    + "It is a screening aid for engineers, not a replacement for them.");

  const o = d.content("The project in one minute", "Introduction");
  const steps = [
    ["Road photo in", "A phone or dashcam photo of a road"],
    ["Image processing", "Check, rotate and resize the photo; explore it with 12 OpenCV operations"],
    ["Learned models", "HOG + SVM classifies patches; the YOLO detector finds and labels damage"],
    ["Result out", "Boxes, damage type, confidence, counts, saved inspection and report"],
  ];
  const w = 2.05;
  steps.forEach(([h, b], i) => {
    const x = 0.5 + i * (w + 0.27);
    const on = focus.includes(i);
    d.CARD(o, x, 1.35, w, 2.55, `step ${i + 1} card`, on ? d.C.accent1 : undefined);
    d.BADGE(o, x + 0.2, 1.55, i + 1, `step ${i + 1}`);
    d.TXT(o, h, { x: x + 0.2, y: 2.1, w: w - 0.35, h: 0.6, fontSize: 15, bold: true, margin: 0, objectName: `step ${i + 1} title` });
    d.TXT(o, b, { x: x + 0.2, y: 2.7, w: w - 0.35, h: 1.15, fontSize: 12, color: d.C.text2, margin: 0, objectName: `step ${i + 1} text` });
    if (i < steps.length - 1) {
      d.TXT(o, "→", { x: x + w - 0.02, y: 2.35, w: 0.3, h: 0.4, fontSize: 18, bold: true, color: d.C.accent6, align: "center", margin: 0 });
    }
  });
  d.TXT(o, focusNote, { x: 0.5, y: 4.15, w: 9.0, h: 0.9, fontSize: 14, italic: true, color: d.C.accent6, objectName: "focus note" });
  o.addNotes("Walk through the four steps from left to right. The highlighted step is the part this presentation is about. "
    + `Data: ${n(SUM.images)} public road photos (RDD2022) from India, China and the United States, with four damage types: `
    + "longitudinal crack, transverse crack, alligator cracking and pothole.");
}

async function save(d, file) {
  const out = path.join(OUT, file);
  await d.pres.writeFile({ fileName: out });
  const skill = process.env.PPTX_SKILL_DIR;
  if (skill) {
    const { applyTheme } = require(path.join(skill, "scripts", "apply_theme.js"));
    await applyTheme(out, THEME);
  }
  console.log("Saved", out, skill ? "(theme applied)" : "(PPTX_SKILL_DIR not set: theme not applied)");
}

// ============================================================================= 1. Digital image processing
function dipDeck() {
  const d = newDeck("Digital Image Processing");
  const S = "Image processing in the project";
  opening(d, "Digital Image Processing", "Seeing road damage with digital image processing",
    "How image processing prepares, explains and protects a road-damage detector", [1],
    "Image processing appears at every stage: exploring photos, cleaning the data, preparing photos for the model, and finding a real bug.");
  d.pres.addSection({ title: S });

  let s = d.content("Four jobs for image processing in this project", S);
  d.cards(s, [
    ["Explore", "An interactive OpenCV lab with 12 operations, each explained, to see what classical methods can and cannot find"],
    ["Clean the data", "Perceptual hashing finds repeated photos of the same place, so training and test sets stay separate"],
    ["Prepare photos", "Correct rotation, check uploads, and shrink large photos without losing thin cracks"],
    ["Test ideas", "Measure whether contrast enhancement or zooming in helps the detector, with a rule fixed in advance"],
  ]);
  s.addNotes("Image processing is not only a first chapter here. It is used to explore images, to protect the dataset "
    + "from leakage, to prepare every photo for the model, and to test improvement ideas. The next slides take each job in turn.");

  s = d.content("The image-processing lab: 12 operations", S);
  d.table(s, [
    ["Group", "Operations", "What it does to a road photo"],
    ["Colour and contrast", "Grayscale · CLAHE", "Removes colour; boosts local contrast so faint cracks stand out"],
    ["Smoothing", "Gaussian · median · bilateral", "Removes noise; median and bilateral keep edges sharper"],
    ["Edges", "Canny", "Marks strong intensity changes, such as crack borders"],
    ["Segmentation", "Thresholding (fixed, Otsu, adaptive)", "Splits pixels into dark and light, e.g. dark cracks or holes"],
    ["Morphology", "Erosion · dilation · opening · closing", "Cleans the mask: removes specks, fills gaps"],
    ["Region", "Region of interest", "Keeps only the road part of the photo"],
  ], { colW: [2.0, 3.0, 4.0], fontSize: 12, rowH: 0.42 });
  d.TXT(s, "Each operation has adjustable parameters and a plain-language explanation in the app; the original image is never changed.",
    { x: 0.5, y: 4.55, w: 9.0, h: 0.5, fontSize: 12, italic: true, color: d.C.accent6 });
  s.addNotes("These are the classic tools from the course, implemented with OpenCV. In the app you pick operations, chain "
    + "them into a pipeline, move sliders, and see the result next to the original. CLAHE means Contrast Limited Adaptive "
    + "Histogram Equalisation: it equalises contrast in small tiles, with a limit so noise is not over-amplified.");

  s = d.content("Contrast and edges on a real road", S);
  s.addImage({ path: FIG("fig_processing_crack_edges.jpg"), x: 0.5, y: 1.2, w: 9.0, h: 1.94, objectName: "crack edges strip" });
  d.BULLETS(s, [
    "CLAHE makes the long crack clearly more visible to a person.",
    "Canny edges fire mostly on buildings, cranes and trees, and catch the crack only in short pieces.",
    "Lesson: an edge detector responds to any strong change, not specifically to damage.",
  ], { x: 0.5, y: 3.35, w: 9.0, h: 1.75, objectName: "edges findings" });
  s.addNotes("Pipeline: grayscale, CLAHE, Gaussian blur, then Canny. Image India_006668 from the public RDD2022 dataset. "
    + "This is a qualitative observation on a few photos, not a measured result.");

  s = d.content("Thresholding and morphology", S);
  s.addImage({ path: FIG("fig_processing_dark_regions.jpg"), x: 0.5, y: 1.2, w: 9.0, h: 1.94, objectName: "dark regions strip" });
  d.BULLETS(s, [
    "Adaptive thresholding picked up clouds, wall lettering and a vehicle, not the low-contrast alligator cracking.",
    "Opening and closing tidy the mask, but cannot make it understand what damage is.",
    "On a synthetic pothole, a 51-pixel window gave a hollow ring; a 101-pixel window filled it: results depend on hand-tuned settings.",
  ], { x: 0.5, y: 3.35, w: 9.0, h: 1.75, objectName: "threshold findings" });
  s.addNotes("Pipeline: median blur, adaptive threshold, opening, closing, on RDD2022 India_008468. The window-size example "
    + "shows the main weakness of hand-made pipelines: settings that work on one image fail on the next. This is why the "
    + "project moves on to learned models, which learn what damage looks like from labelled examples.");

  s = d.content("Perceptual hashing keeps the test set honest", S);
  s.addImage({ path: FIG("fig_dhash16_pairs.jpg"), x: 0.5, y: 1.2, w: 4.6, h: 3.7, sizing: { type: "contain", w: 4.6, h: 3.7 },
    objectName: "dhash pairs" });
  d.BULLETS(s, [
    "Dashcams take many photos of the same spot. If one is in training and its twin in testing, the score is inflated.",
    "dHash: shrink to a tiny grey image, compare neighbouring pixels, and get a 256-bit fingerprint.",
    `Photos within ${SUM.settings.dup_distance} bits of each other are kept in the same split.`,
    `A 64-bit hash first chained ${n(V1.near_duplicate_groups.largest_group)} unrelated photos into one group; 256 bits fixed it.`,
  ], { x: 5.3, y: 1.25, w: 4.2, h: 3.8, fontSize: 13, objectName: "dhash notes" });
  s.addNotes("This is image processing used for data quality. The difference hash (dHash) turns each photo into a short "
    + "fingerprint that changes little when the photo changes little. Similar fingerprints mean the same place. "
    + "The first version, with only 64 bits, grouped too much; checking the groups by eye found the problem.");

  s = d.content("Does image enhancement help the detector?", S);
  const ek = Object.keys(ENH.variants);
  const eLabel = { baseline: "No change", clahe: "CLAHE", imgsz640: "Larger input", tiled: "Tiled zoom-in", clahe_tiled: "CLAHE + tiles" };
  s.addChart(d.pres.charts.BAR, [{ name: "Validation mAP@50", labels: ek.map((k) => eLabel[k]), values: ek.map((k) => ENH.variants[k].mAP50) }],
    { x: 0.5, y: 1.2, w: 5.2, h: 3.9, barDir: "bar", chartColors: [CLASS_HEX[0]], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisLabelFormatCode: "0.0", showLegend: false,
      showTitle: true, title: `Detector score on ${n(ENH.images)} validation photos`, ...d.chartBase(), objectName: "enhancement chart" });
  d.BULLETS(s, [
    "Rule written before testing: keep a change only if it improves the score.",
    `CLAHE dropped the score from ${f2(ENH.variants.baseline.mAP50)} to ${f2(ENH.variants.clahe.mAP50)}.`,
    "The model learned from normal photos, so enhanced photos look unfamiliar to it.",
    "Nothing was adopted: preprocessing must match training.",
  ], { x: 5.9, y: 1.3, w: 3.6, h: 3.7, fontSize: 14, objectName: "enhancement notes" });
  s.addNotes("A controlled experiment with the first-stage model. Each variant was scored on the same validation photos with "
    + "the same tool. The lesson is important for image processing: an enhancement that looks better to a human can make "
    + "a trained model worse, because it changes the input distribution. The test set was not used.");

  s = d.content("A resizing bug was hiding the cracks", S);
  s.addImage({ path: SFIG("fig_resize_aliasing.png"), x: 0.5, y: 1.15, w: 9.0, h: 3.1, sizing: { type: "contain", w: 9.0, h: 3.1 },
    objectName: "resize figure" });
  d.BULLETS(s, [
    `Phone photos (4,080 px) were shrunk to the model's ${DET.imgsz} px in one bilinear step, which reads only a few pixels: thin cracks broke up.`,
    "Fix: area averaging for large photos. Dataset photos are at most 720 px, so their scores did not change.",
  ], { x: 0.5, y: 4.3, w: 9.0, h: 0.85, fontSize: 13, paraSpaceAfter: 4, objectName: "resize notes" });
  s.addNotes("This is sampling and aliasing from the course, in a real system. Shrinking by 6.4 times with bilinear "
    + "interpolation samples about one pixel in six, so a crack two or three pixels wide is often skipped. Area averaging "
    + "uses every pixel, so the crack survives as a fainter but continuous line. It was found because a WhatsApp copy of "
    + "a photo, already shrunk, was detected better than the original.");

  s = d.content("After the fix: 26 new One Unit photos", S);
  d.STAT(s, 0.5, 1.35, 3.0, `${OUF[0]} of ${OUF[1]}`, "damaged-road photos flagged", "one unit flagged");
  d.STAT(s, 0.5, 2.95, 3.0, `${OUS[1] - OUS[0]} of ${OUS[1]}`, "sound-road photos left clean", "one unit clean");
  d.BULLETS(s, [
    "Taken after the fix; the model never saw them; nothing was tuned on them.",
    "I sorted each photo as damaged or sound before running the model.",
    "Mistakes: one pothole lane missed, one dark stain flagged.",
    { text: "Limits: one area, one afternoon, whole-photo scoring.", options: { italic: true } },
  ], { x: 3.9, y: 1.35, w: 5.6, h: 3.7, objectName: "one unit notes" });
  s.addNotes("The photos are not shown because they include people and number plates. Before the resizing fix, my earlier "
    + "cracked-road photo got no detection at all. After it, the model noticed damage in most new photos.");

  s = d.content("Image handling inside the app", S);
  d.cards(s, [
    ["Rotation", "Phones store photos sideways with an orientation tag; the app turns them upright first"],
    ["Checks", "Rejects corrupt files, unsupported types, files over 20 MB and images over 8,000 px"],
    ["Resizing", `Large photos are area-averaged to ${DET.imgsz} px before detection; boxes are mapped back to full size`],
    ["Drawing", "Boxes, labels and confidence are drawn on a copy; the original is stored unchanged"],
  ]);
  s.addNotes("These steps are invisible to the user but essential. Each one is covered by automated tests, including "
    + "corrupt and disguised files and the resizing fix.");

  d.dark("What image processing taught this project", [
    { text: "It helps people see damage, but cannot recognise it alone", options: { bullet: true, breakLine: true } },
    { text: "Preprocessing must match what the model was trained on", options: { bullet: true, breakLine: true } },
    { text: "Sampling matters: correct resizing recovered missed cracks", options: { bullet: true, breakLine: true } },
    { text: "Perceptual hashing protected the test from repeated photos", options: { bullet: true } },
  ], "Summary").addNotes("Close with these four points and invite questions. Key numbers: CLAHE "
    + `${f2(ENH.variants.baseline.mAP50)} → ${f2(ENH.variants.clahe.mAP50)}; One Unit ${OUF[0]} of ${OUF[1]} flagged after the resizing fix.`);
  return save(d, "1_Digital_Image_Processing.pptx");
}

// ============================================================================= 2. Machine learning
function mlDeck() {
  const d = newDeck("Machine Learning");
  const S = "Classical machine learning";
  opening(d, "Machine Learning", "Classifying road damage with classical machine learning",
    "HOG features and a linear support vector machine, trained and tested fairly", [2],
    "This presentation covers the classical machine-learning part: hand-designed HOG features with a linear SVM, as a baseline for the deep-learning detector.");
  d.pres.addSection({ title: S });

  let s = d.content("The machine-learning task", S);
  d.cards(s, [
    ["Input", `A square patch of road, resized to ${HP.size} × ${HP.size} grey pixels`],
    ["Features", `HOG turns the patch into ${n(HOG_LEN)} numbers describing edge directions`],
    ["Model", "A linear support vector machine learns a boundary between classes"],
    ["Output", "One of 5 classes: background, longitudinal, transverse, alligator, pothole"],
  ]);
  s.addNotes("The dataset gives boxes, not one label per image, so I cut a patch around each box. This turns the problem "
    + "into standard supervised classification, which a classical model can learn. It is a baseline: a simple, explainable "
    + "method to compare with deep learning.");

  s = d.content("Data: RDD2022 from three countries", S);
  d.STAT(s, 0.5, 1.3, 2.4, n(SUM.images), "labelled road photos", "images stat");
  d.STAT(s, 0.5, 2.6, 2.4, "3", "countries: India, China, US", "countries stat");
  d.STAT(s, 0.5, 3.9, 2.4, "4", "damage classes", "classes stat");
  const ctry = ["India", "China_MotorBike", "United_States"];
  s.addChart(d.pres.charts.BAR, CODES.map((c) => ({ name: `${c} ${NAMES[c].toLowerCase()}`, labels: ["India", "China", "United States"],
    values: ctry.map((k) => INSPECT[k].boxes_per_label[c] || 0) })),
  { x: 3.2, y: 1.2, w: 6.3, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: CLASS_HEX, showValue: true,
    dataLabelPosition: "outEnd", showLegend: true, legendPos: "t", showTitle: true, title: "Labelled boxes per country",
    valAxisLabelFormatCode: "#,##0", dataLabelFormatCode: "#,##0", ...d.chartBase(), objectName: "class counts chart" });
  s.addNotes("RDD2022 is a public dataset with a CC BY 4.0 licence. India alone had very few transverse cracks, so the US and "
    + "China were added. Classes are imbalanced: there are far more longitudinal cracks than potholes, which affects how "
    + "results must be measured.");

  s = d.content("A fair split: no place in both training and testing", S);
  const sp = SUM.splits;
  d.table(s, [
    ["Split", "Photos", "Location groups", "Used for"],
    ["Training", n(sp.train.images), n(sp.train.groups), "Learning the model"],
    ["Validation", n(sp.val.images), n(sp.val.groups), "Choosing settings"],
    ["Test", n(sp.test.images), n(sp.test.groups), "Final score, used once"],
  ], { colW: [2.0, 1.8, 2.2, 3.0], y: 1.3 });
  d.BULLETS(s, [
    "Repeated photos of one place are grouped (perceptual hashing) and a whole group goes to one split.",
    "Otherwise the model could score well by remembering a place, not by recognising damage.",
    "Remaining similarity was measured and reported, not assumed to be zero.",
  ], { x: 0.5, y: 3.0, w: 9.0, h: 2.1, fontSize: 14, objectName: "split notes" });
  s.addNotes("This is data leakage prevention, a core machine-learning idea. The split is 70/15/15 by groups, with a fixed "
    + "random seed so it can be reproduced. The validation set chooses settings; the test set is only for the final score.");

  s = d.content("From boxes to training patches", S);
  s.addImage({ path: SFIG("fig_patch_examples.jpg"), x: 0.5, y: 1.15, w: 5.4, h: 3.9, sizing: { type: "contain", w: 5.4, h: 3.9 },
    objectName: "patch examples" });
  d.BULLETS(s, [
    "Damage patch: a square around each labelled box, 10% larger, so crack direction is not distorted.",
    "Background patch: a random square of road that touches no box.",
    "Patches that partly overlap a box are thrown away, never guessed.",
    `${n(sumVals(PATCHES.train))} training and ${n(sumVals(PATCHES.test))} test patches.`,
  ], { x: 6.1, y: 1.25, w: 3.4, h: 3.8, fontSize: 13, objectName: "patch notes" });
  s.addNotes("Explicit rules make the labels trustworthy. Background means 'no labelled damage', which is not quite the "
    + "same as 'certainly no damage', because people who labelled the photos may have missed some.");

  s = d.content("Features: Histogram of Oriented Gradients", S);
  s.addImage({ path: SFIG("fig_hog_example.png"), x: 0.5, y: 1.15, w: 9.0, h: 2.75, sizing: { type: "contain", w: 9.0, h: 2.75 },
    objectName: "hog figure" });
  d.BULLETS(s, [
    `The patch is divided into ${HP.pixels_per_cell} × ${HP.pixels_per_cell}-pixel cells; each cell counts edge directions in ${HP.orientations} bins.`,
    `Cells are normalised in ${HP.cells_per_block} × ${HP.cells_per_block} blocks, so lighting matters less: ${n(HOG_LEN)} numbers per patch.`,
    "Cracks are lines, and HOG is built to describe lines and their direction.",
  ], { x: 0.5, y: 4.0, w: 9.0, h: 1.15, fontSize: 13, paraSpaceAfter: 3, objectName: "hog notes" });
  s.addNotes("HOG is a hand-designed feature: a human decided what to measure. The gradient at each pixel gives an edge "
    + "strength and direction; the histogram per cell summarises them; block normalisation (L2-Hys) reduces the effect of "
    + "brightness. Deep learning, by contrast, learns its own features.");

  s = d.content("Classifier: a linear support vector machine", S);
  const cs = Object.keys(SVM.C_search_on_val);
  s.addChart(d.pres.charts.BAR, [{ name: "Validation macro-F1", labels: cs.map((c) => `C = ${c}`), values: cs.map((c) => SVM.C_search_on_val[c].val_macro_f1) }],
    { x: 0.5, y: 1.2, w: 4.8, h: 3.9, barDir: "col", chartColors: [CLASS_HEX[0]], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.000", valAxisMinVal: 0.5, valAxisMaxVal: 0.58, valAxisLabelFormatCode: "0.00", showLegend: false,
      showTitle: true, title: "Choosing C on the validation set", ...d.chartBase(), objectName: "c search chart" });
  d.BULLETS(s, [
    "An SVM finds the boundary with the widest margin between classes.",
    "Features are standardised; rare classes get more weight so they are not ignored.",
    `C controls how strictly errors are punished. Best on validation: C = ${SVM.best_C}.`,
    "The test set was not used to choose anything.",
  ], { x: 5.5, y: 1.3, w: 4.0, h: 3.8, fontSize: 14, objectName: "svm notes" });
  s.addNotes("Five classes are handled one-versus-rest. Small C means a softer margin that tolerates errors; large C fits "
    + "training data more tightly and can overfit. The scores across C are close, so the choice is not critical. Note the "
    + "chart's axis starts at 0.5 to make the small differences visible.");

  s = d.content("How the results are measured", S);
  d.cards(s, [
    ["Precision", "Of the patches called 'pothole', how many really were potholes?"],
    ["Recall", "Of the real potholes, how many did the model find?"],
    ["F1", "One score that balances precision and recall"],
    ["Macro-F1", "The average F1 over all 5 classes, so rare classes count as much as common ones"],
  ]);
  s.addNotes("Accuracy alone would be misleading with imbalanced classes: a model that ignores potholes could still look "
    + "accurate. Macro-F1 treats every class equally, so it is the main score here.");

  s = d.content("Results on the test set", S);
  d.STAT(s, 0.5, 1.3, 2.6, f2(SVM.test.macro_f1), "test macro-F1", "macro f1");
  d.STAT(s, 0.5, 2.6, 2.6, f2(SVM.test.accuracy), "test accuracy", "accuracy");
  d.TXT(s, `${n(SVM.test.patches)} test patches, scored once`, { x: 0.5, y: 3.9, w: 2.6, h: 0.5, fontSize: 12, color: d.C.accent6 });
  const lab = ["background", ...CODES];
  s.addChart(d.pres.charts.BAR, ["precision", "recall", "f1-score"].map((m, i) => ({
    name: m === "f1-score" ? "F1" : m[0].toUpperCase() + m.slice(1), labels: lab, values: lab.map((c) => SVM.test.per_class[c][m]) })),
  { x: 3.3, y: 1.2, w: 6.2, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: ["5B6770", "A7B0B6", CLASS_HEX[0]],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", showTitle: true, title: "Per class (test)",
    ...d.chartBase(), objectName: "svm class chart" });
  s.addNotes(`Longitudinal cracks score best (F1 ${f2(SVM.test.per_class.D00["f1-score"])}); alligator cracking is hardest `
    + `(F1 ${f2(SVM.test.per_class.D20["f1-score"])}). Random guessing among 5 classes would give about 0.2, so the model has `
    + "learned something real, but it is far from perfect.");

  s = d.content("Where it goes wrong", S);
  s.addImage({ path: FIG("fig_hog_svm_confusion.png"), x: 0.5, y: 1.15, w: 5.4, h: 3.95, sizing: { type: "contain", w: 5.4, h: 3.95 },
    objectName: "confusion matrix" });
  d.BULLETS(s, [
    `Alligator cracking is often called a longitudinal crack (${pct(cmShare("D20", "D00"))} of D20 patches).`,
    "Painted lane lines look like cracks to HOG: both are strong straight edges.",
    "Faint cracks are sometimes called background.",
  ], { x: 6.1, y: 1.3, w: 3.4, h: 3.8, fontSize: 14, objectName: "error notes" });
  s.addNotes("The confusion matrix shows true classes in rows and predictions in columns. The errors make sense: alligator "
    + "cracking is made of crack lines, and shrinking a large area to 64 by 64 pixels blurs its mesh pattern. These "
    + "observations come from the matrix and a sample of misclassified patches.");

  s = d.content("More data fixed a class", S);
  d.STAT(s, 0.5, 1.3, 4.2, `${f2(SVM_IN.test.per_class.D10["f1-score"])} → ${f2(SVM.test.per_class.D10["f1-score"])}`,
    "transverse-crack F1: India only → three countries", "d10 stat");
  d.table(s, [
    ["Test country", "Patches", "Accuracy"],
    ...Object.entries(SVM_PC).map(([c, v]) => [c.replace("_", " "), n(v.patches), f2(v.accuracy)]),
  ], { x: 5.0, y: 1.3, w: 4.5, colW: [2.1, 1.2, 1.2], fontSize: 13 });
  d.BULLETS(s, [
    `India had only ${INSPECT.India.boxes_per_label.D10} transverse-crack boxes, too few to learn from.`,
    "A scan of other countries' labels chose the US and China before downloading them.",
  ], { x: 0.5, y: 3.2, w: 9.0, h: 1.8, fontSize: 14, objectName: "data notes" });
  s.addNotes("This is the most important machine-learning lesson of the project: the model could not learn a class it had "
    + "almost never seen. Adding data, not changing the algorithm, fixed it. Performance on India's own patches stayed about the same.");

  s = d.content("Classical ML compared with deep learning", S);
  d.cards(s, [
    ["HOG + SVM", `Classifies a patch that is already centred on a possible defect. Hand-designed features. Fast and explainable. Macro-F1 ${f2(SVM.test.macro_f1)}.`],
    ["YOLO detector", `Finds and classifies damage anywhere in a full photo. Learns its own features. Test mAP@50 ${f2(O.mAP50)}.`],
    ["Not comparable", "Different tasks and different scores. The SVM is the baseline that shows what learned features add."],
  ]);
  s.addNotes("Never compare the SVM's F1 with the detector's mAP directly: one classifies given patches, the other must "
    + "also find the damage. Only the detector can inspect a whole photo by itself, which is why the app uses it.");

  d.dark("What this part of the project shows", [
    { text: "A fair split matters as much as the model", options: { bullet: true, breakLine: true } },
    { text: "HOG + linear SVM learns real damage patterns: macro-F1 " + f2(SVM.test.macro_f1), options: { bullet: true, breakLine: true } },
    { text: "More data, not a new algorithm, fixed the weakest class", options: { bullet: true, breakLine: true } },
    { text: "Its mistakes (lane lines, alligator cracks) explain why deep learning was next", options: { bullet: true } },
  ], "Summary").addNotes("Close and invite questions. Be ready to explain HOG, the SVM margin, the parameter C, and why macro-F1 is used.");
  return save(d, "2_Machine_Learning.pptx");
}

// ============================================================================= 3. Deep learning
function dlDeck() {
  const d = newDeck("Deep Learning");
  const S = "Deep learning";
  opening(d, "Deep Learning", "Detecting road damage with deep learning",
    "A YOLO11n object detector, trained by transfer learning and tested on real Bahawalpur roads", [2],
    "This presentation covers the deep-learning detector: the model the app uses to find damage in a full photo.");
  d.pres.addSection({ title: S });

  let s = d.content("The task: object detection", S);
  d.cards(s, [
    ["Input", "A whole road photo of any size"],
    ["Where", "A box around each damaged area"],
    ["What", "Its type: longitudinal, transverse, alligator or pothole"],
    ["How sure", "A confidence score from 0 to 1; boxes below the threshold are hidden"],
  ]);
  s.addNotes("Detection is harder than classification: the model must find the damage, not only label a patch someone "
    + "already cut out. The app's default threshold is 0.25. A confidence score is the model's own rating, not a calibrated "
    + "probability.");

  s = d.content("The model: YOLO11n", S);
  d.cards(s, [
    ["Backbone", "Convolutional layers learn features: edges first, then textures, then crack-like shapes"],
    ["Neck", "Combines features from several scales, so small and large damage can both be found"],
    ["Head", "Predicts boxes, classes and confidence for every area of the image in one pass"],
    ["Clean-up", "Non-maximum suppression keeps the best box when several overlap"],
  ], 1.35, 3.05);
  d.TXT(s, "YOLO = 'You Only Look Once': the whole image is processed in a single forward pass. The nano model has about 2.6 million parameters.",
    { x: 0.5, y: 4.5, w: 9.0, h: 0.6, fontSize: 12, italic: true, color: d.C.accent6 });
  s.addNotes("This is a convolutional neural network. Unlike HOG, nobody designs the features: the network learns them by "
    + "gradient descent. The nano size was chosen because training had to run on a laptop.");

  s = d.content("Transfer learning", S);
  d.BULLETS(s, [
    "Start from a model already trained on COCO, a large general dataset of everyday objects.",
    "Its early layers already detect edges and textures, which are useful for roads too.",
    "Only the final class layer is new: 6 of 499 weight tensors start from scratch.",
    "This needs far less data and computing time than training from zero.",
  ], { x: 0.5, y: 1.35, w: 5.2, h: 3.7, objectName: "transfer notes" });
  d.CARD(s, 6.0, 1.35, 3.5, 3.5, "transfer card");
  d.TXT(s, [
    { text: "Pretrained on COCO", options: { bold: true, breakLine: true } },
    { text: "general shapes and textures", options: { breakLine: true } },
    { text: "↓", options: { breakLine: true, fontSize: 20 } },
    { text: "Fine-tuned on RDD2022", options: { bold: true, breakLine: true } },
    { text: `${n(SUM.splits.train.images)} road photos`, options: { breakLine: true } },
    { text: "↓", options: { breakLine: true, fontSize: 20 } },
    { text: "Road-damage detector", options: { bold: true } },
  ], { x: 6.2, y: 1.55, w: 3.1, h: 3.1, fontSize: 14, align: "center", objectName: "transfer flow" });
  s.addNotes("Transfer learning is the key reason this was possible on modest hardware. The pretrained weights are an "
    + "AGPL-3.0 Ultralytics model.");

  s = d.content("Training on a laptop", S);
  d.table(s, [
    ["", "Stage 1", "Stage 2: fine-tuning"],
    ["Image size", `${yamlVal(ARGS1, "imgsz")} px`, `${yamlVal(ARGS2, "imgsz")} px`],
    ["Epochs", yamlVal(ARGS1, "epochs"), yamlVal(ARGS2, "epochs")],
    ["Batch size", yamlVal(ARGS1, "batch"), yamlVal(ARGS2, "batch")],
    ["Optimiser", "AdamW, learning rate 0.00125", `AdamW, learning rate ${yamlVal(ARGS2, "lr0")}`],
    ["Starting weights", "COCO-pretrained YOLO11n", "Best stage 1 weights"],
    ["Augmentation", "Mosaic, colour jitter, shifts, scaling, flips", "Same; mosaic off for last 5 epochs"],
  ], { colW: [2.2, 3.4, 3.4], fontSize: 12, rowH: 0.36 });
  d.TXT(s, "The laptop GPU throttled to 139 MHz from heat, so both stages ran on the CPU: about 21 h and 15 h.",
    { x: 0.5, y: 4.55, w: 9.0, h: 0.5, fontSize: 12, italic: true, color: d.C.accent6 });
  s.addNotes("An epoch is one pass over all training photos. Mosaic augmentation combines four photos into one, which "
    + "helps the model see damage in new contexts. Stage 2 used larger images so thin cracks keep more pixels, and a lower "
    + "learning rate so it adjusts the existing model gently instead of starting over.");

  s = d.content("Learning curve", S);
  s.addChart(d.pres.charts.LINE, [
    { name: "mAP@50", labels: HIST.map((r) => String(r.epoch)), values: HIST.map((r) => r["metrics/mAP50(B)"]) },
    { name: "mAP@50–95", labels: HIST.map((r) => String(r.epoch)), values: HIST.map((r) => r["metrics/mAP50-95(B)"]) },
  ], { x: 0.5, y: 1.2, w: 6.2, h: 3.9, chartColors: [CLASS_HEX[0], CLASS_HEX[1]], lineSize: 2, lineDataSymbolSize: 5,
    showLegend: true, legendPos: "t", showTitle: true, title: "Validation score per epoch (stage 2 from epoch 21)",
    valAxisMinVal: 0, valAxisMaxVal: 0.6, valAxisLabelFormatCode: "0.0", ...d.chartBase(), objectName: "learning curve" });
  d.BULLETS(s, [
    `Stage 1 rose from ${f2(H1[0]["metrics/mAP50(B)"])} to ${f2(H1[H1.length - 1]["metrics/mAP50(B)"])}.`,
    "Stage 2 dipped as the model adapted to bigger images, then climbed higher.",
    "The best epoch is chosen on validation data, never on the test set.",
  ], { x: 6.9, y: 1.3, w: 2.6, h: 3.8, fontSize: 13, objectName: "curve notes" });
  s.addNotes("The curve was still rising slightly at the end, so more epochs might help a little. Validation is checked after "
    + "every epoch; the weights with the best validation score are kept.");

  s = d.content("How a detector is measured", S);
  d.cards(s, [
    ["IoU", "Overlap between a predicted box and the true box: 0 = none, 1 = perfect"],
    ["Precision and recall", "Correct boxes among all predicted; true damage found among all labelled"],
    ["mAP@50", "Average precision over all thresholds, counting a box as correct at IoU ≥ 0.5"],
    ["mAP@50–95", "The same, averaged over stricter IoU levels up to 0.95: rewards tight boxes"],
  ]);
  s.addNotes("mAP means mean average precision, averaged over the four classes. mAP@50 is forgiving about box position; "
    + "mAP@50–95 is strict. The project reports both, per class and per country.");

  s = d.content(`Test results on ${n(DET.images)} unseen photos`, S);
  d.STAT(s, 0.5, 1.3, 2.6, f3(O.mAP50), "test mAP@50", "map50");
  d.STAT(s, 0.5, 2.55, 2.6, f3(O.mAP50_95), "test mAP@50–95", "map5095");
  d.STAT(s, 0.5, 3.8, 2.6, `${BENCH.devices["cuda:0"].warm_median_ms} ms`, `per photo on the GPU (CPU: ${BENCH.devices.cpu.warm_median_ms} ms)`, "speed");
  s.addChart(d.pres.charts.BAR, [
    { name: "Precision", labels: CODES, values: CODES.map((c) => O.per_class[c].precision) },
    { name: "Recall", labels: CODES, values: CODES.map((c) => O.per_class[c].recall) },
    { name: "mAP@50", labels: CODES, values: CODES.map((c) => O.per_class[c].mAP50) },
  ], { x: 3.3, y: 1.2, w: 6.2, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: ["5B6770", "A7B0B6", CLASS_HEX[0]],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", showTitle: true, title: "Per class (test)",
    ...d.chartBase(), objectName: "class chart" });
  s.addNotes(`Cracks are found best; potholes are weakest (recall ${f2(O.per_class.D40.recall)}): most labelled potholes `
    + "are missed, often because they are small and far away in dashcam photos. Speed was measured on mains power and varies "
    + "with the laptop's temperature.");

  s = d.content("India, closest to Pakistan, is the hardest", S);
  const ck = ["China_MotorBike", "United_States", "India"];
  s.addChart(d.pres.charts.BAR, [{ name: "Test mAP@50", labels: ["China (close-up)", "United States", "India (dashcam)"], values: ck.map((k) => PC[k].mAP50) }],
    { x: 0.5, y: 1.2, w: 5.2, h: 3.9, barDir: "col", chartColors: [CLASS_HEX[0]], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: false,
      showTitle: true, title: "Test mAP@50 per country", ...d.chartBase(), objectName: "country chart" });
  d.BULLETS(s, [
    "Close-up road views work best.",
    "In wide dashcam views, damage is small and far away.",
    `India: ${EA.per_country.India.D40.fn} of ${EA.per_country.India.D40.tp + EA.per_country.India.D40.fn} potholes missed at 0.25.`,
  ], { x: 6.0, y: 1.3, w: 3.5, h: 3.7, objectName: "country notes" });
  s.addNotes("Reporting results per country shows where the model works and where it does not, instead of one average that "
    + "hides the weak area. The likely causes (viewpoint, input size, class mix) were not each tested separately.");

  s = d.content("Was fine-tuning at 640 px worth it?", S);
  const labs = ["All", "China", "United States", "India"];
  const vals = (e) => [e.overall.mAP50, ...ck.map((k) => e.per_country[k].mAP50)];
  s.addChart(d.pres.charts.BAR, [
    { name: `Stage 1 (${BASE_DET.imgsz} px)`, labels: labs, values: vals(BASE_DET) },
    { name: `Final (${DET.imgsz} px)`, labels: labs, values: vals(DET) },
  ], { x: 0.5, y: 1.2, w: 5.4, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: ["A7B0B6", CLASS_HEX[0]],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", showTitle: true, title: "Test mAP@50",
    ...d.chartBase(), objectName: "stage chart" });
  d.BULLETS(s, [
    "Rule written before training finished: adopt only if validation mAP@50–95 rises by at least 0.005.",
    `It rose ${f3(COMPARE.models.current.mAP50_95)} → ${f3(COMPARE.models.candidate.mAP50_95)}: adopted.`,
    { text: "Better overall, but India did not clearly improve.", options: { bold: true } },
  ], { x: 6.1, y: 1.3, w: 3.4, h: 3.8, fontSize: 14, objectName: "stage notes" });
  s.addNotes("Fixing the decision rule in advance stops me from choosing whichever result looks best afterwards. "
    + `A 1,280-pixel input was tested the same way and rejected (validation mAP@50 ${f3(HIGH.models.current.mAP50)} → ${f3(HIGH.models.candidate.mAP50)}).`);

  s = d.content("Where the detector goes wrong", S);
  s.addImage({ path: FIG("fig_detector_false_alarms.jpg"), x: 0.5, y: 1.2, w: 4.9, h: 3.68, objectName: "false alarm gallery" });
  d.BULLETS(s, [
    "Wrong-class mistakes are rare; most errors are misses or extra boxes.",
    "Some 'false alarms' sit on real cracks but are boxed differently from the label.",
    "Painted lane lines still fool it sometimes.",
    "Small, distant potholes are missed.",
  ], { x: 5.7, y: 1.3, w: 3.8, h: 3.7, objectName: "error notes" });
  s.addNotes("These are the test photos with the most confident false alarms: green is the true label, red is the "
    + "prediction. They are observations from a sample of images, not measured rates.");

  s = d.content("Real roads: 26 photos from One Unit, Bahawalpur", S);
  d.STAT(s, 0.5, 1.35, 3.0, `${OUF[0]} of ${OUF[1]}`, "damaged-road photos flagged", "one unit flagged");
  d.STAT(s, 0.5, 2.95, 3.0, `${OUS[1] - OUS[0]} of ${OUS[1]}`, "sound-road photos left clean", "one unit clean");
  d.BULLETS(s, [
    "First test on Pakistani roads the model never saw; nothing was tuned on them.",
    "Before this, a resizing bug was found and fixed: large photos lost thin cracks.",
    "Mistakes: a pothole lane missed, a dark stain flagged, a pothole called alligator cracking.",
    { text: "Limits: one area, one afternoon, whole-photo scoring.", options: { italic: true } },
  ], { x: 3.9, y: 1.35, w: 5.6, h: 3.7, objectName: "one unit notes" });
  s.addNotes("I sorted the photos into damaged and sound before the model saw them; that sorting is the answer key. The "
    + "photos are not shown because they contain people and number plates. This is encouraging but narrow evidence.");

  s = d.content("From trained model to working app", S);
  d.cards(s, [
    ["Version", `Every result records the model version (${DEPLOYED.version}) and settings`],
    ["Threshold", "The user can move the confidence threshold to trade missed damage against false alarms"],
    ["Records", "Inspections are saved in a database with the user's own notes kept separate"],
    ["Honesty", "Every result says it is a screening aid, not an engineering assessment"],
  ]);
  s.addNotes("Deep learning is only useful if it is deployed carefully. The model version is a fingerprint of the weights "
    + "file, so any saved result can be traced to the exact model that produced it.");

  d.dark("What the deep-learning part shows", [
    { text: `Transfer learning made a working detector possible on a laptop: test mAP@50 ${f2(O.mAP50)}`, options: { bullet: true, breakLine: true } },
    { text: "Decisions were fixed in advance and tested on unseen data", options: { bullet: true, breakLine: true } },
    { text: `Real roads: ${OUF[0]} of ${OUF[1]} damaged photos flagged at One Unit`, options: { bullet: true, breakLine: true } },
    { text: "Next: more areas, more potholes, box-level local labels", options: { bullet: true } },
  ], "Summary").addNotes("Close and invite questions. Be ready to explain transfer learning, mAP, why India is harder, and "
    + "why the test set is used only once.");
  return save(d, "3_Deep_Learning.pptx");
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  await dipDeck();
  await mlDeck();
  await dlDeck();
})();
