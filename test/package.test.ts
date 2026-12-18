/** Registry and public interface. */
import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import * as nsa from "../src/index.js";
import { maxDifference } from "./helpers.js";

const root = new URL("../", import.meta.url);
const read = (path: string): string =>
  readFileSync(new URL(path, root), "utf8").replaceAll("\r\n", "\n");

test("the registry is complete", () => {
  const exported = Object.entries(nsa)
    .filter(
      ([name, value]) =>
        typeof value === "function" &&
        value.prototype instanceof nsa.BaseNSA &&
        !["BaseSphereNSA", "PopulationNSA"].includes(name),
    )
    .map(([name]) => name)
    .sort();
  expect(exported).toEqual(nsa.modelNames().sort());
  expect(exported).toHaveLength(43);
  for (const info of Object.values(nsa.MODEL_INFO)) {
    expect(["core", "interpretation"]).toContain(info.fidelity);
    expect(info.doi === "" || info.doi.startsWith("10.")).toBe(true);
    expect(nsa.MODEL_CLASSES[info.name]).toBe(info.modelClass);
    expect(nsa.modelName(new info.modelClass())).toBe(info.name);
    expect(info.modelClass.name).toBe(info.name);
  }
});

test("buildModel", () => {
  const model = nsa.buildModel("VDetector", { nDetectors: 5, nGrid: 9 });
  expect(model).toBeInstanceOf(nsa.VDetector);
  expect((model.params as unknown as { nDetectors: number }).nDetectors).toBe(5);
  expect("nGrid" in model.params).toBe(false);
  expect(() => nsa.buildModel("VDetector", { nDetectrs: 5 })).toThrow(TypeError);
  expect(() => nsa.buildModel("VDetector", { nDetectrs: 5 })).toThrow(/nDetectrs/);
  expect(() => nsa.buildModel("Nope")).toThrow(/Unknown NSA model/);
  expect(nsa.modelInfo("NSSAC").online).toBe(true);
  expect(nsa.parameterNames("RNSA")).toContain("maxAge");
});

test("loadModel rejects foreign data", () => {
  expect(() => nsa.loadModel("{}")).toThrow(/Not a detector/);
  expect(() => nsa.loadModel({ format: "nsa-od", formatVersion: 2 } as never)).toThrow(/format 2/);
  expect(() =>
    nsa.loadModel({ format: "nsa-od", formatVersion: 1, model: "Nope", params: {}, state: {} }),
  ).toThrow(/Unknown detector class/);
});

test("the version matches package.json", () => {
  const manifest = JSON.parse(read("package.json")) as { version: string };
  expect(nsa.VERSION).toBe(manifest.version);
  expect(read("CHANGELOG.md")).toContain(`## ${manifest.version}`);
});

test("the algorithm table is current", () => {
  const listed = [...read("docs/algorithms.md").matchAll(/^\| `(\w+)` +\|/gm)].map((m) => m[1]);
  expect(listed.sort()).toEqual(nsa.modelNames().sort());
});

test("generateData and evaluate", () => {
  const { XTrain, XTest, yTest } = nsa.generateData({ nFeatures: 3, randomState: 0 });
  expect([XTrain.rows, XTrain.cols]).toEqual([300, 3]);
  expect([XTest.rows, XTest.cols]).toEqual([200, 3]);
  expect(yTest.reduce((a, b) => a + b, 0)).toBe(20);
  expect(nsa.evaluate(yTest, Float64Array.from(yTest)).rocAuc).toBe(1);
  expect(nsa.evaluate(yTest, Float64Array.from(yTest)).averagePrecision).toBe(1);
  expect(() => nsa.generateData({ contamination: 0.9 })).toThrow(nsa.ValueError);
});

test("metrics agree with scikit-learn", () => {
  // roc_auc_score and average_precision_score on the same values.
  const y = [0, 0, 1, 1, 0, 1, 0, 0, 1, 0];
  const scores = [0.1, 0.4, 0.35, 0.8, 0.4, 0.4, 0.2, 0.9, 0.7, 0.05];
  expect(nsa.rocAuc(y, scores)).toBeCloseTo(0.7083333333333334, 12);
  expect(nsa.averagePrecision(y, scores)).toBeCloseTo(0.5595238095238095, 12);
  expect(() => nsa.rocAuc([0, 0], [1, 2])).toThrow(nsa.ValueError);
});

test("scores are invariant to feature units", () => {
  const { XTrain, XTest } = nsa.generateData({ randomState: 0 });
  const scale = [1000.0, 0.01];
  const shift = [5.0, -3.0];
  const rescale = (X: nsa.Matrix): number[][] =>
    X.toArray().map((row) => row.map((value, j) => value * scale[j]! + shift[j]!));
  const a = new nsa.VDetector({ randomState: 0 }).fit(XTrain);
  const b = new nsa.VDetector({ randomState: 0 }).fit(rescale(XTrain));
  expect(maxDifference(a.decisionFunction(XTest), b.decisionFunction(rescale(XTest)))).toBeLessThan(
    1e-8,
  );
});

test("warnings go to the handler", () => {
  const seen: string[] = [];
  const previous = nsa.setWarningHandler((message) => seen.push(message));
  expect(typeof previous).toBe("function");
  nsa.setWarningHandler(null);
  expect(seen).toEqual([]);
});
