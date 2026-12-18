// Save a fitted detector as JSON and load it again.
//
// Run from a checkout:  npm run build && node examples/save-and-load.mjs
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { VORNSA, generateData, loadModel } from "nsa-od";

const { XTrain, XTest } = generateData({ randomState: 0 });
const model = new VORNSA({ randomState: 0 }).fit(XTrain);

const file = join(mkdtempSync(join(tmpdir(), "nsa-od-")), "model.json");
writeFileSync(file, JSON.stringify(model));
console.log(`Saved ${model.constructor.name} to ${file}`);
console.log(`File size: ${(readFileSync(file).length / 1024).toFixed(0)} KiB`);

const restored = loadModel(readFileSync(file, "utf8"));
const before = model.decisionFunction(XTest);
const after = restored.decisionFunction(XTest);
console.log(`Same class:  ${restored.constructor === model.constructor}`);
console.log(`Same scores: ${before.every((score, i) => score === after[i])}`);
