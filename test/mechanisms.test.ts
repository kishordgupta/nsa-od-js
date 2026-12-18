/** Properties that every detector, or the shared machinery, must have. */
import { expect, test } from "vitest";
import {
  BaseSphereNSA,
  MODEL_CLASSES,
  MODEL_INFO,
  Matrix,
  RandomState,
  SelfSpace,
  VDetector,
  ValueError,
  estimateCoverage,
  modelNames,
  type BaseNSA,
  type MatrixLike,
} from "../src/index.js";
import { data, maxDifference, moons, share } from "./helpers.js";

// These accept a match on a training sample by design: suppressed outliers,
// and populations that each see only part of the self set.
const NOT_SELF_TOLERANT = new Set(["ORNSA", "MNSA"]);
// Detectors with their own notion of the self radius.
const OWN_SELF_RADIUS = new Set([
  ...NOT_SELF_TOLERANT,
  "AINSA",
  "ANSA",
  "BIORVNSA",
  "BoundaryVDetector",
  "DENSA",
  "FtNSA",
  "HNSAIDSA",
  "NSAII",
  "PRR2NSA",
]);
const MODELS = modelNames().sort();

test.each(MODELS.filter((name) => !NOT_SELF_TOLERANT.has(name)))(
  "no detector matches self: %s",
  (name) => {
    // The defining property of negative selection.
    const model = new MODEL_CLASSES[name]!({ randomState: 0 }).fit(moons());
    expect(Math.max(...model.decisionFunction(moons()))).toBeLessThanOrEqual(1e-9);
  },
);

test.each(
  MODELS.filter(
    (name) => MODEL_CLASSES[name]!.prototype instanceof BaseSphereNSA && !OWN_SELF_RADIUS.has(name),
  ),
)("spheres respect the self radius: %s", (name) => {
  const model = new MODEL_CLASSES[name]!({ randomState: 0 }).fit(moons()) as BaseSphereNSA;
  const space = model.space;
  const gap = space.nearestDistance(model.detectors);
  for (let j = 0; j < model.detectorCount; j++) {
    expect(model.detectorRadii[j]).toBeGreaterThan(0);
    expect(model.detectorRadii[j]! + space.selfRadius).toBeLessThanOrEqual(gap[j]! + 1e-9);
  }
  // Hence the score can never exceed the distance to self.
  const points = space.sample(new RandomState(1), 500);
  const bound = space.clearance(points);
  const scores = model.scoreScaled(points);
  for (let i = 0; i < points.rows; i++) expect(scores[i]).toBeLessThanOrEqual(bound[i]! + 1e-9);
});

test("variants are distinct", () => {
  // No detector may be an alias of another one.
  const { XTrain, XTest } = data();
  const rng = new RandomState(0);
  const mix = rng.normalMatrix(2, 3);
  const widen = (X: Matrix): Matrix => {
    const out = new Matrix(X.rows, 5);
    for (let i = 0; i < X.rows; i++) {
      out.set(i, 0, X.get(i, 0));
      out.set(i, 1, X.get(i, 1));
      for (let k = 0; k < 3; k++) {
        out.set(i, 2 + k, X.get(i, 0) * mix.get(0, k) + X.get(i, 1) * mix.get(1, k));
      }
    }
    return out;
  };
  const train = widen(XTrain);
  const tested = widen(XTest);
  const nonself = new Matrix(15, 5, rng.uniformArray(75, -6, 6));
  const all = Matrix.vstack([train, nonself]);
  const yAll = [...new Array<number>(train.rows).fill(0), ...new Array<number>(15).fill(1)];
  const center = [Array.from(train.columnMean())];
  const scores = new Map<string, Float64Array>();
  for (const name of modelNames()) {
    // Labels and feedback are part of what defines some variants.
    const model = new MODEL_CLASSES[name]!({ randomState: 0 });
    if (MODEL_INFO[name]!.semiSupervised) model.fit(all, yAll);
    else model.fit(train);
    if (MODEL_INFO[name]!.online) {
      (model as BaseNSA & { partialFit(X: MatrixLike): unknown }).partialFit(center);
    }
    scores.set(name, model.decisionFunction(tested));
  }
  const same: string[] = [];
  const names = [...scores.keys()];
  for (let a = 0; a < names.length; a++) {
    for (let b = a + 1; b < names.length; b++) {
      const x = scores.get(names[a]!)!;
      const y = scores.get(names[b]!)!;
      let close = true;
      for (let i = 0; close && i < x.length; i++) {
        close = Math.abs(x[i]! - y[i]!) <= 1e-8 + 1e-5 * Math.abs(y[i]!);
      }
      if (close) same.push(`${names[a]}=${names[b]}`);
    }
  }
  // IVRNSA speeds up V-detector and is meant to find the same detectors.
  expect(same.filter((pair) => pair !== "VDetector=IVRNSA" && pair !== "IVRNSA=VDetector")).toEqual(
    [],
  );
});

test("the score is the margin of the best detector", () => {
  // Regression: 0.x scores of the Python package were 1-NN distances.
  const few = new VDetector({ nDetectors: 1, randomState: 0 }).fit(moons());
  const center = few.detectors.row(0);
  const radius = few.detectorRadii[0]!;
  const points = few.space.sample(new RandomState(0), 50);
  const expected = Array.from(
    { length: 50 },
    (_, i) => radius - Math.hypot(points.get(i, 0) - center[0]!, points.get(i, 1) - center[1]!),
  );
  expect(maxDifference(few.scoreScaled(points), expected)).toBeLessThan(1e-12);
});

test("V-detector stops at the coverage target", () => {
  const model = new VDetector({
    nDetectors: 2000,
    maxCandidates: 200000,
    targetCoverage: 0.9,
    randomState: 0,
  }).fit(data().XTrain);
  expect(model.coverageReached).toBe(true);
  expect(model.coverageLowerBound).toBeGreaterThanOrEqual(0.9);
  expect(model.detectorCount).toBeLessThan(2000);
  expect(estimateCoverage(model, 5000, 1)).toBeGreaterThanOrEqual(0.9);
});

test("more detectors cover more", () => {
  const [low, high] = [5, 100].map((n) =>
    estimateCoverage(new VDetector({ nDetectors: n, randomState: 0 }).fit(moons()), 2048, 0),
  );
  expect(high!).toBeGreaterThan(low!);
});

test("impossible settings throw", () => {
  expect(() => new VDetector({ selfRadius: 5.0 }).fit(moons())).toThrow(/No detector survived/);
  const invalid: Record<string, number>[] = [
    { nDetectors: 0 },
    { nDetectors: 2.5 },
    { selfRadius: -1 },
    { maxCandidates: 0 },
    { targetCoverage: 1.5 },
    { confidence: 1.0 },
  ];
  for (const params of invalid) {
    const key = Object.keys(params)[0]!;
    expect(() => new VDetector(params).fit(moons())).toThrow(new RegExp(key));
    expect(() => new VDetector(params).fit(moons())).toThrow(ValueError);
  }
});

test("a failed fit leaves the detector unfitted", () => {
  const model = new VDetector({ randomState: 0 }).fit(moons());
  expect(() => model.setParams({ selfRadius: 5.0 }).fit(moons())).toThrow(ValueError);
  expect(model.detectors).toBeUndefined();
  expect(model.isFitted).toBe(false);
});

test("the automatic self radius handles sparse data", () => {
  const space = new SelfSpace(
    Matrix.from([
      [0.0, 0.0],
      [1.0, 1.0],
    ]),
  );
  const points = space.sample(new RandomState(1), 2000);
  expect(share(Array.from(space.clearance(points), (value) => value > 0))).toBeGreaterThan(0.4);
});
