// Checks the published package from an ES module.
import assert from "node:assert/strict";
import { VDetector, generateData, loadModel, modelNames, rocAuc } from "nsa-od";

assert.equal(modelNames().length, 43);
const { XTrain, XTest, yTest } = generateData({ randomState: 0 });
const model = new VDetector({ randomState: 0 }).fit(XTrain);
const scores = model.decisionFunction(XTest);
assert.ok(rocAuc(yTest, scores) > 0.9);
const restored = loadModel(JSON.stringify(model));
assert.deepEqual(Array.from(restored.predict(XTest)), Array.from(model.predict(XTest)));
console.log("ESM import works");
