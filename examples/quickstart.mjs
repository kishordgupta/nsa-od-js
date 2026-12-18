// Fit a V-detector on normal data and score new samples.
//
// Run from a checkout:  npm run build && node examples/quickstart.mjs
import { VDetector, evaluate, generateData } from "nsa-od";

// XTrain holds normal samples only; XTest has 10% outliers.
const { XTrain, XTest, yTest } = generateData({ randomState: 42 });

const model = new VDetector({ randomState: 42 });
model.fit(XTrain);

const alarms = model.isNonself(XTest); // true where a detector matches
const scores = model.decisionFunction(XTest); // higher is more abnormal
const labels = model.predict(XTest); // 1 is an outlier

const share = (values) => values.filter(Boolean).length / values.length;
const outliers = Array.from(yTest, (label) => label === 1);

console.log(`Detectors kept:        ${model.detectorCount}`);
console.log(`Threshold:             ${model.threshold.toFixed(4)}`);
console.log(
  `isNonself on outliers: ${(100 * share(alarms.filter((_, i) => outliers[i]))).toFixed(1)}%`,
);
console.log(
  `predict on outliers:   ${(100 * share(Array.from(labels).filter((_, i) => outliers[i]))).toFixed(1)}%`,
);
console.log(
  `predict on normal:     ${(100 * share(Array.from(labels).filter((_, i) => !outliers[i]))).toFixed(1)}%`,
);
const quality = evaluate(yTest, scores);
console.log(`ROC AUC:               ${quality.rocAuc.toFixed(3)}`);
console.log(`Average precision:     ${quality.averagePrecision.toFixed(3)}`);
