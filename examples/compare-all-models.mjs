// Fit every detector on the same data and print its quality and speed.
//
// Run from a checkout:  npm run build && node examples/compare-all-models.mjs
import { MODEL_INFO, buildModel, generateData, modelNames, rocAuc } from "nsa-od";

const { XTrain, XTest, yTest } = generateData({ contamination: 0.2, randomState: 3 });
const normal = Array.from(yTest, (label) => label === 0);

console.log("detector            family            ROC AUC  false alarms  fit (ms)");
for (const name of modelNames()) {
  const model = buildModel(name, { randomState: 0 });
  const start = performance.now();
  model.fit(XTrain);
  const elapsed = performance.now() - start;
  const labels = Array.from(model.predict(XTest)).filter((_, i) => normal[i]);
  const falseAlarms = labels.filter(Boolean).length / labels.length;
  console.log(
    name.padEnd(20) +
      MODEL_INFO[name].family.padEnd(18) +
      rocAuc(yTest, model.decisionFunction(XTest)).toFixed(3).padStart(7) +
      `${(100 * falseAlarms).toFixed(1)}%`.padStart(14) +
      elapsed.toFixed(0).padStart(10),
  );
}
