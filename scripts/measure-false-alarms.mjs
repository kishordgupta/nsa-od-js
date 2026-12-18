// Measures, for every detector, how much new normal data `predict` flags,
// how many anomalies it finds, and how long `fit` takes, with and without
// calibration folds. The numbers in docs/thresholds.md come from this script.
//
// Usage: npm run build && node scripts/measure-false-alarms.mjs
import { RandomState, buildModel, generateData, makeMoons, modelNames } from "nsa-od";

const RATES = [0.01, 0.05, 0.1];
const KINDS = ["moons", 2, 8]; // 2 and 8: number of features
const SEEDS = [0, 1, 2];

/** 1600 normal samples, shuffled. */
function normalData(kind, seed) {
  if (kind === "moons") return makeMoons(1600, { noise: 0.08, randomState: seed });
  return generateData({ nTrain: 1600, nFeatures: kind, randomState: seed }).XTrain;
}

/** Anomalies: uniform points around the moons, or the outliers of generateData. */
function anomalies(kind, seed) {
  if (kind === "moons") {
    return new RandomState(seed + 100).uniformMatrix(400, [-1.5, -1.0], [2.5, 1.5]);
  }
  const { XTest, yTest } = generateData({
    nTrain: 10,
    nTest: 800,
    nFeatures: kind,
    contamination: 0.5,
    randomState: seed + 100,
  });
  return XTest.filterRows(yTest);
}

const share = (labels) => labels.reduce((total, label) => total + label, 0) / labels.length;
const percent = (value) => `${(100 * value).toFixed(1)}%`.padStart(7);
const mean = (rows, column) => rows.reduce((total, row) => total + row[column], 0) / rows.length;
const worst = (rows, column) => Math.max(...rows.map((row) => row[column]));

// Columns of a run: for folds 5 then null, for each rate: false alarms, detected; then seconds.
const all = [];
console.log(
  "detector            folds: false alarms at 1% 5% 10%  none: false alarms at 1% 5% 10%",
);
for (const name of modelNames()) {
  const runs = [];
  for (const kind of KINDS) {
    for (const seed of SEEDS) {
      const X = normalData(kind, seed);
      const XTrain = X.sliceRows(0, 300);
      const XNew = X.sliceRows(600);
      const XAnomalies = anomalies(kind, seed);
      const run = [];
      for (const folds of [5, null]) {
        let seconds = 0;
        for (const contamination of RATES) {
          const model = buildModel(name, {
            contamination,
            calibrationFolds: folds,
            randomState: seed,
          });
          const start = performance.now();
          model.fit(XTrain);
          seconds += (performance.now() - start) / 1000;
          run.push(share(model.predict(XNew)), share(model.predict(XAnomalies)));
        }
        run.push(seconds);
      }
      runs.push(run);
    }
  }
  all.push(...runs);
  console.log(
    name.padEnd(20) +
      [0, 2, 4].map((c) => percent(mean(runs, c))).join("") +
      "      " +
      [7, 9, 11].map((c) => percent(mean(runs, c))).join(""),
  );
}
console.log(
  `\n${all.length} runs: ${modelNames().length} detectors x ${KINDS.length} data sets x ${SEEDS.length} seeds`,
);
console.log("                              1%     5%    10%");
console.log(`false alarms, folds:      ${[0, 2, 4].map((c) => percent(mean(all, c))).join("")}`);
console.log(`false alarms, no folds:   ${[7, 9, 11].map((c) => percent(mean(all, c))).join("")}`);
console.log(`worst run, folds:         ${[0, 2, 4].map((c) => percent(worst(all, c))).join("")}`);
console.log(`anomalies found, folds:   ${[1, 3, 5].map((c) => percent(mean(all, c))).join("")}`);
console.log(`anomalies found, no folds:${[8, 10, 12].map((c) => percent(mean(all, c))).join("")}`);
console.log(`fit time with folds / without: ${(mean(all, 6) / mean(all, 13)).toFixed(2)}`);
console.log(`mean fit time with folds: ${((1000 * mean(all, 6)) / RATES.length).toFixed(0)} ms`);
