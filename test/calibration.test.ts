/** How `threshold` is set, and what `predict` flags on new data. */
import { afterEach, describe, expect, test } from "vitest";
import {
  MODEL_CLASSES,
  MODEL_INFO,
  Matrix,
  NSNAD,
  RandomState,
  VDetector,
  ValueError,
  generateData,
  loadModel,
  modelNames,
  setWarningHandler,
  type BaseNSA,
  type MatrixLike,
  type SelfSpace,
  type Spheres,
} from "../src/index.js";
import { percentile } from "../src/core/stats.js";
import { data, maxDifference, share } from "./helpers.js";

const MODELS = modelNames().sort();
const ONLINE = MODELS.filter((name) => MODEL_INFO[name]!.online);

type Online = BaseNSA & {
  partialFit(X: MatrixLike, y?: ArrayLike<number> | null): Online;
  foldTwins?: BaseNSA[];
  foldIndex?: Int32Array;
};

const online = (name: string, params: Record<string, unknown> = {}): Online =>
  new MODEL_CLASSES[name]!({ randomState: 0, ...params }) as Online;

const mean = (values: ArrayLike<number>): number => {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i]!;
  return total / values.length;
};

/** Normal samples only: 300 to train on and 1000 unseen. */
const normal = (() => {
  let cached: [Matrix, Matrix] | undefined;
  return (): [Matrix, Matrix] => {
    if (!cached) {
      const X = generateData({ nTrain: 1300, randomState: 0 }).XTrain;
      cached = [X.sliceRows(0, 300), X.sliceRows(300)];
    }
    return cached;
  };
})();

afterEach(() => {
  setWarningHandler(null);
});

test.each(MODELS)("predict keeps the false alarm rate: %s", (name) => {
  // Regression: version 1.0 of the Python package flagged up to 60% of new
  // normal data at 10%.
  const [XTrain, XNew] = normal();
  const model = new MODEL_CLASSES[name]!({ contamination: 0.1, randomState: 0 }).fit(XTrain);
  expect(share(model.predict(XNew))).toBeLessThanOrEqual(0.15);
  expect(share(model.labels)).toBeLessThanOrEqual(0.1 + 1e-9);
});

test.each(["OALIDetector", "VDetector", "VORNSA"])(
  "training scores alone raise false alarms: %s",
  (name) => {
    const [XTrain, XNew] = normal();
    const model = new MODEL_CLASSES[name]!({
      contamination: 0.1,
      calibrationFolds: null,
      randomState: 0,
    }).fit(XTrain);
    expect(share(model.predict(XNew))).toBeGreaterThan(0.15);
  },
);

test.each([0.02, 0.05, 0.2])("false alarm rate follows contamination %f", (contamination) => {
  const [XTrain, XNew] = normal();
  const rate = share(new VDetector({ contamination, randomState: 0 }).fit(XTrain).predict(XNew));
  expect(rate).toBeGreaterThanOrEqual(contamination / 3);
  expect(rate).toBeLessThanOrEqual(1.5 * contamination);
});

test.each(MODELS)("folds do not change the detectors: %s", (name) => {
  const { XTrain, XTest } = data();
  const model = new MODEL_CLASSES[name]!({ randomState: 0 });
  const plain = model.clone().setParams({ calibrationFolds: null }).fit(XTrain);
  model.fit(XTrain);
  expect(maxDifference(model.decisionFunction(XTest), plain.decisionFunction(XTest))).toBe(0);
  expect(model.isNonself(XTest)).toEqual(plain.isNonself(XTest));
});

test.each(MODELS)("held-out scores are reproducible: %s", (name) => {
  const { XTrain } = data();
  const a = new MODEL_CLASSES[name]!({ randomState: 0 }).fit(XTrain);
  const b = new MODEL_CLASSES[name]!({ randomState: 0 }).fit(XTrain);
  expect(maxDifference(a.decisionScores, b.decisionScores)).toBe(0);
  expect(a.threshold).toBe(b.threshold);
  expect(Array.from(a.decisionScores).every(Number.isFinite)).toBe(true);
});

test("training rows score higher when held out", () => {
  const [XTrain] = normal();
  const model = new VDetector({ randomState: 0 }).fit(XTrain);
  const seen = model.decisionFunction(XTrain);
  expect(mean(model.decisionScores)).toBeGreaterThan(mean(seen));
  expect(model.threshold).toBeGreaterThan(percentile(seen, 90));
});

test.each([2, 3, 10, 1000])("number of folds: %i", (folds) => {
  const { XTrain } = data();
  const model = new VDetector({ calibrationFolds: folds, randomState: 0 }).fit(XTrain);
  expect(model.decisionScores).toHaveLength(XTrain.rows);
});

test.each([0, 1, -3, 2.5, true, "5"])("invalid folds: %s", (folds) => {
  expect(() => new VDetector({ calibrationFolds: folds as number }).fit(data().XTrain)).toThrow(
    /calibrationFolds/,
  );
});

describe.each(MODELS)("very small training sets: %s", (name) => {
  test.each([1, 2, 3])("%i rows", (nSamples) => {
    const X = data().XTrain.sliceRows(0, nSamples);
    setWarningHandler((message) => {
      throw new Error(`unexpected warning: ${message}`);
    });
    const model = new MODEL_CLASSES[name]!({ randomState: 0 }).fit(X);
    expect(model.decisionScores).toHaveLength(nSamples);
    expect(model.predict(X)).toHaveLength(nSamples);
  });
});

test("a shared RandomState moves on between fits", () => {
  const { XTrain } = data();
  const shared = new RandomState(4);
  const first = new VDetector({ randomState: shared }).fit(XTrain);
  const again = new VDetector({ randomState: shared }).fit(XTrain);
  expect(maxDifference(first.detectors.data, again.detectors.data)).toBeGreaterThan(0);
  const a = new VDetector({ randomState: new RandomState(7) }).fit(XTrain);
  const b = new VDetector({ randomState: 7 }).fit(XTrain);
  expect(maxDifference(a.detectors.data, b.detectors.data)).toBe(0);
  expect(a.threshold).toBe(b.threshold);
  // Without a seed, two fits differ.
  const c = new VDetector().fit(XTrain);
  const d = new VDetector().fit(XTrain);
  expect(maxDifference(c.detectors.data, d.detectors.data)).toBeGreaterThan(0);
});

test("falls back when a fold cannot be fitted", () => {
  class Fragile extends VDetector {
    protected override generate(space: SelfSpace, rng: RandomState): Spheres {
      if (space.samples.rows < 200) {
        throw new ValueError("No detector survived negative selection.");
      }
      return super.generate(space, rng);
    }
  }
  const { XTrain } = data();
  const warnings: string[] = [];
  setWarningHandler((message) => warnings.push(message));
  const model = new Fragile({ randomState: 0 }).fit(XTrain);
  expect(warnings).toHaveLength(1);
  expect(warnings[0]).toMatch(/training scores/);
  expect(maxDifference(model.decisionScores, model.decisionFunction(XTrain))).toBeLessThan(1e-9);
});

test("errors other than ValueError are not swallowed", () => {
  class Broken extends VDetector {
    protected override generate(space: SelfSpace, rng: RandomState): Spheres {
      if (space.samples.rows < 200) throw new TypeError("a bug");
      return super.generate(space, rng);
    }
  }
  expect(() => new Broken({ randomState: 0 }).fit(data().XTrain)).toThrow(TypeError);
});

test("labelled rows are held out too", () => {
  const { XTrain } = data();
  const attacks = new RandomState(0).normalMatrix(20, 2, 0, 0.15);
  const X = Matrix.vstack([XTrain, attacks]);
  const y = [...new Array<number>(XTrain.rows).fill(0), ...new Array<number>(20).fill(1)];
  const model = new NSNAD({ randomState: 0 }).fit(X, y);
  expect(model.decisionScores).toHaveLength(X.rows);
  expect(model.nonselfSamples.rows).toBe(20);
  expect(model.space.samples.rows).toBe(XTrain.rows);
  // One labelled attack is enough: every fold still has self samples.
  const single = new NSNAD({ randomState: 0 }).fit(
    X.sliceRows(0, XTrain.rows + 1),
    y.slice(0, XTrain.rows + 1),
  );
  expect(Array.from(single.decisionScores).every(Number.isFinite)).toBe(true);
});

describe.each(ONLINE)("online: %s", (name) => {
  const fresh = (size: number, scale = 0.1): Matrix =>
    new RandomState(0).normalMatrix(size, 2, 0, scale);

  test("partialFit keeps rows held out", () => {
    const { XTrain } = data();
    const model = online(name).fit(XTrain) as Online;
    const rows = fresh(60);
    model.partialFit(rows);
    model.partialFit([[rows.get(0, 0) + 0.01, rows.get(0, 1) + 0.01]], [1]);
    const seen = model.decisionFunction(Matrix.vstack([XTrain, rows]));
    expect(model.decisionScores).toHaveLength(seen.length);
    expect(mean(model.decisionScores)).toBeGreaterThan(mean(seen));
    expect(model.foldTwins).toHaveLength(5);
    model.foldTwins!.forEach((twin, index) => {
      expect(twin.space.samples.rows).toBe(
        model.foldIndex!.filter((fold) => fold !== index).length,
      );
      expect(Array.from(twin.space.low)).toEqual(Array.from(model.space.low));
    });
  });

  test("partialFit without folds scores seen rows", () => {
    const { XTrain } = data();
    const model = online(name, { calibrationFolds: null }).fit(XTrain) as Online;
    const rows = fresh(60);
    model.partialFit(rows);
    expect(
      maxDifference(model.decisionScores, model.decisionFunction(Matrix.vstack([XTrain, rows]))),
    ).toBeLessThan(1e-9);
  });

  // Also after half of the normal data has moved to a new region.
  test.each([0.0, 6.0])("false alarm rate with a shift of %f", (shift) => {
    const X = generateData({ nTrain: 1500, randomState: 1 }).XTrain;
    const later = X.copy();
    for (let i = 0; i < later.rows; i++) later.set(i, 0, later.get(i, 0) + shift);
    const model = online(name, { contamination: 0.1 }).fit(X.sliceRows(0, 300)) as Online;
    for (let start = 300; start < 600; start += 100) {
      model.partialFit(later.sliceRows(start, start + 100));
    }
    const unseen = Matrix.vstack([X.sliceRows(600, 1050), later.sliceRows(1050)]);
    const rate = share(model.predict(unseen));
    expect(rate).toBeGreaterThanOrEqual(0.03);
    expect(rate).toBeLessThanOrEqual(0.15);
  });

  test("survives saving and refitting", () => {
    const { XTrain } = data();
    const model = online(name).fit(XTrain) as Online;
    const copy = loadModel<Online>(JSON.stringify(model));
    const rows = fresh(40);
    model.partialFit(rows);
    copy.partialFit(rows);
    expect(maxDifference(model.decisionScores, copy.decisionScores)).toBe(0);
    model.fit(XTrain);
    expect(model.foldIndex).toHaveLength(XTrain.rows);
    // Folds are optional after the fact, too.
    model.setParams({ calibrationFolds: null });
    model.partialFit(rows);
    expect(
      maxDifference(model.decisionScores, model.decisionFunction(Matrix.vstack([XTrain, rows]))),
    ).toBeLessThan(1e-9);
    // Folds that missed an update are not used again.
    model.setParams({ calibrationFolds: 5 });
    model.partialFit(rows);
    expect(
      maxDifference(
        model.decisionScores,
        model.decisionFunction(Matrix.vstack([XTrain, rows, rows])),
      ),
    ).toBeLessThan(1e-9);
  });
});
