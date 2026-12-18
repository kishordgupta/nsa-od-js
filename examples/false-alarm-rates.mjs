// Measure false alarms on fresh normal data for each way to raise an alarm.
//
// Prints the share of unseen normal samples that each rule flags, averaged
// over three kinds of data and three seeds. `predict` is shown with its
// default threshold, and with `calibrationFolds: null`, which sets the
// threshold on the training scores.
//
// Run from a checkout:  npm run build && node examples/false-alarm-rates.mjs
import { buildModel, generateData, makeMoons } from "nsa-od";

const MODELS = ["VDetector", "RNSA", "GridNSA", "FtNSA", "VORNSA", "RChunkNSA"];
const COLUMNS = [
  "predict 1%",
  "predict 10%",
  "no folds 1%",
  "no folds 10%",
  "isNonself",
  "held-out 1%",
];

/** Normal samples only, shuffled. `kind` is "moons" or a number of features. */
function normalData(kind, seed, n = 1600) {
  if (kind === "moons") return makeMoons(n, { noise: 0.08, randomState: seed });
  return generateData({ nTrain: n, nFeatures: kind, randomState: seed }).XTrain;
}

const share = (flags) => Array.from(flags).filter(Boolean).length / flags.length;

/** Share of new normal samples flagged by each rule. */
function falseAlarms(name, X, seed) {
  const XTrain = X.sliceRows(0, 300);
  const XHoldout = X.sliceRows(300, 600);
  const XNew = X.sliceRows(600);
  const rates = [];
  let model;
  for (const folds of [5, null]) {
    for (const contamination of [0.01, 0.1]) {
      model = buildModel(name, { contamination, calibrationFolds: folds, randomState: seed });
      rates.push(share(model.fit(XTrain).predict(XNew)));
    }
  }
  // Your own held-out normal data: the 99th percentile of its scores.
  const held = Array.from(model.decisionFunction(XHoldout)).sort((a, b) => a - b);
  const position = 0.99 * (held.length - 1);
  const below = Math.floor(position);
  const cut =
    held[below] + (held[Math.min(below + 1, held.length - 1)] - held[below]) * (position - below);
  rates.push(share(model.isNonself(XNew)));
  rates.push(share(Array.from(model.decisionFunction(XNew), (score) => score > cut)));
  return rates;
}

console.log("false alarms".padEnd(13) + COLUMNS.map((column) => column.padStart(14)).join(""));
for (const name of MODELS) {
  const runs = [];
  for (const kind of ["moons", 2, 8]) {
    for (let seed = 0; seed < 3; seed++) runs.push(falseAlarms(name, normalData(kind, seed), seed));
  }
  const means = COLUMNS.map(
    (_, column) => runs.reduce((total, run) => total + run[column], 0) / runs.length,
  );
  console.log(
    name.padEnd(13) + means.map((rate) => `${(100 * rate).toFixed(1)}%`.padStart(14)).join(""),
  );
}
