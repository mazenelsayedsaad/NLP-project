// Builds slides/presentation.pptx.  Usage: node slides/make_slides.js
const path = require("path");
const PptxGenJS = require("pptxgenjs");
const p = new PptxGenJS();
p.layout = "LAYOUT_16x9";
const NAVY = "1F2A44", TEAL = "0F766E";

function slide(title, notes) {
  const s = p.addSlide();
  s.background = { color: "FFFFFF" };
  s.addShape("rect", { x: 0, y: 0, w: 0.18, h: 5.625, fill: { color: TEAL } });
  s.addText(title, { x: 0.5, y: 0.25, w: 9, h: 0.7, fontSize: 28, bold: true, color: NAVY, isTextBox: true });
  s.addNotes(notes);
  return s;
}
function bullets(s, items, opt = {}) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x: 0.5, y: 1.2, w: 9, h: 3.9, fontSize: 18, color: NAVY, valign: "top", paraSpaceAfter: 14, isTextBox: true, ...opt });
}
function table(s, rows, y) {
  s.addTable(rows.map((r, i) => r.map(c => ({ text: c, options: { bold: i === 0,
    fill: { color: i === 0 ? "D7EDEA" : "FFFFFF" } } }))),
    { x: 0.5, y, w: 9, fontSize: 15, color: NAVY, border: { pt: 0.5, color: "CBD5E1" }, rowH: 0.36 });
}

bullets(slide("Stereotype detection in YouTube comments", "Introduce the team and the task."),
  ["SemEval-2027 Task 8 (StereoQueerEval), Subtask A, English",
   "Stereotypes targeting LGBTQIA+ people: yes / no",
   "Team: Mazen ELasyed saad, Wael Mounir Hussein, yousry Hani Mohamed (Alexandria University)"]);
bullets(slide("Data and the leakage problem", "Explain why we split by video."),
  ["2,989 comments from 245 videos; 44.4% contain a stereotype",
   "Comments of one video share topic and context",
   "Split by video: 2,147 train / 421 dev / 421 test",
   "All choices made on dev; test is reported, never used to select"]);
bullets(slide("System", "Walk through the ladder; each step changes one thing."),
  ["Baselines: majority, TF-IDF + logistic regression (2 inputs), frozen MiniLM",
   "A: fine-tuned MiniLM on the comment",
   "B: + video title and description",
   "C: + auxiliary hate-speech task",
   "D: + adversarial perturbation of embeddings (FGM)",
   "Ensembles: seed average, and hybrid with TF-IDF"]);
table(slide("Results (macro-F1)", "D has one seed only. Stress that differences are small."),
  [["System", "Dev", "Test"], ["Majority", "0.358", "0.358"], ["TF-IDF", "0.718", "0.725"],
   ["Frozen MiniLM", "0.702", "0.715"], ["A: comment", "0.765", "0.757"], ["B: + context", "0.739", "0.726"],
   ["C: + multi-task", "0.750", "0.740"], ["D: + FGM (1 seed)", "0.732", "0.749"],
   ["Selected: B + TF-IDF", "0.773", "0.749"]], 1.15);
const f = slide("Comparison", "Selected system was chosen on dev.");
f.addImage({ path: path.join(__dirname, "..", "results", "macro_f1.png"), x: 0.5, y: 1.1, w: 9, h: 4,
  altText: "Bar chart of dev and test macro-F1 per system" });
bullets(slide("Where it fails", "Examples are paraphrased."),
  ["59 false positives, 46 false negatives (421 test comments)",
   "Missed: sarcasm, slang use of “gay”, implied religious opposition",
   "False alarms: supportive or neutral comments that mention identity or religion",
   "Common thread: stance is not captured",
   "Weakest length bin: 1–10 words (accuracy 0.713)"]);
bullets(slide("Takeaways", "End with the honest conclusion, then run the demo: python src/demo.py"),
  ["Fine-tuning gives a modest gain over a strong n-gram baseline",
   "No added component helped consistently",
   "Selected vs TF-IDF: +0.024 test, 95% CI −0.017 to 0.066 (not significant)",
   "Next: grouped cross-validation, larger encoder, identity-bias tests"]);
p.writeFile({ fileName: path.join(__dirname, "presentation.pptx") });
