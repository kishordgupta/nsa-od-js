/** The estimator contract, checked for every detector. */
import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, test } from "vitest";
import {
  MODEL_CLASSES,
  Matrix,
  NotFittedError,
  RandomState,
  ValueError,
  loadModel,
  modelNames,
  rocAuc,
  type BaseNSA,
} from "../src/index.js";
import { data, maxDifference, share } from "./helpers.js";

const MODELS = modelNames().sort();

function make(name: string, params: Record<string, unknown> = {}): BaseNSA {
  return new MODEL_CLASSES[name]!({ randomState: 0, ...params });
}

const sources = new Map<string, string>();
for (const folder of ["../src/models/", "../src/base/"]) {
  for (const file of readdirSync(new URL(folder, import.meta.url))) {
    sources.set(
      folder + file,
      readFileSync(new URL(folder + file, import.meta.url), "utf8").replaceAll("\r\n", "\n"),
    );
  }
}

/** Source text of the files that define a class and its parents. */
function sourceOf(name: string): string {
  const parts: string[] = [];
  let prototype = MODEL_CLASSES[name]!.prototype as object | null;
  while (prototype && prototype !== Object.prototype) {
    const className = prototype.constructor.name;
    for (const text of sources.values()) {
      if (new RegExp(`export (abstract )?class ${className} `).test(text)) parts.push(text);
    }
    prototype = Object.getPrototypeOf(prototype) as object | null;
  }
  return parts.join("\n");
}

describe.each(MODELS)("%s", (name) => {
  test("fit sets the fitted properties", () => {
    const { XTrain } = data();
    const model = make(name, { contamination: 0.1 });
    expect(model.isFitted).toBe(false);
    expect(model.fit(XTrain)).toBe(model);
    expect(model.isFitted).toBe(true);
    expect(model.decisionScores).toHaveLength(XTrain.rows);
    expect(Array.from(model.decisionScores).every(Number.isFinite)).toBe(true);
    expect(share(model.labels)).toBeLessThanOrEqual(0.1 + 1e-9);
    expect(Array.from(model.labels)).toEqual(
      Array.from(model.decisionScores, (score) => (score > model.threshold ? 1 : 0)),
    );
  });

  test("predictions", () => {
    const { XTrain, XTest } = data();
    const model = make(name).fit(XTrain);
    const scores = model.decisionFunction(XTest);
    expect(Array.from(model.predict(XTest))).toEqual(
      Array.from(scores, (score) => (score > model.threshold ? 1 : 0)),
    );
    expect(model.isNonself(XTest)).toEqual(Array.from(scores, (score) => score > 0));
    for (const method of ["linear", "unify"] as const) {
      const proba = model.predictProba(XTest, method);
      expect([proba.rows, proba.cols]).toEqual([XTest.rows, 2]);
      for (let i = 0; i < proba.rows; i++) {
        expect(proba.get(i, 0) + proba.get(i, 1)).toBeCloseTo(1, 12);
        expect(Math.min(proba.get(i, 0), proba.get(i, 1))).toBeGreaterThanOrEqual(0);
      }
    }
    const confidence = model.predictConfidence(XTest);
    expect(confidence.every((value) => value >= 0 && value <= 1)).toBe(true);
  });

  test("detects outliers", () => {
    const { XTrain, XTest, yTest } = data();
    const scores = make(name).fit(XTrain).decisionFunction(XTest);
    expect(rocAuc(yTest, scores)).toBeGreaterThan(0.9);
  });

  test("training scores match decisionFunction without calibration folds", () => {
    const { XTrain } = data();
    const model = make(name, { calibrationFolds: null }).fit(XTrain);
    expect(maxDifference(model.decisionScores, model.decisionFunction(XTrain))).toBeLessThan(1e-9);
  });

  test("scores do not depend on the batch", () => {
    const { XTrain, XTest } = data();
    const model = make(name).fit(XTrain);
    const rows = XTest.sliceRows(0, 20);
    const full = model.decisionFunction(rows);
    const single = rows.toArray().map((row) => model.decisionFunction([row])[0]!);
    expect(maxDifference(full, single)).toBeLessThan(1e-9);
  });

  test("accepts plain arrays and typed rows", () => {
    const { XTrain, XTest } = data();
    const expected = make(name).fit(XTrain).decisionFunction(XTest);
    const fromArrays = make(name).fit(XTrain.toArray()).decisionFunction(XTest.toArray());
    expect(maxDifference(fromArrays, expected)).toBe(0);
    const typed = Array.from({ length: XTest.rows }, (_, i) => XTest.row(i));
    expect(maxDifference(make(name).fit(XTrain).decisionFunction(typed), expected)).toBe(0);
  });

  test("does not change its input", () => {
    const { XTrain, XTest } = data();
    const train = XTrain.copy();
    const tested = XTest.copy();
    make(name).fit(train).decisionFunction(tested);
    expect(maxDifference(train.data, XTrain.data)).toBe(0);
    expect(maxDifference(tested.data, XTest.data)).toBe(0);
  });

  test("points far outside are non-self", () => {
    const { XTrain } = data();
    const model = make(name).fit(XTrain);
    const far = [
      [1e3, 1e3],
      [-1e3, 0.0],
      [0.0, 1e6],
    ];
    expect(model.isNonself(far)).toEqual([true, true, true]);
    expect(Array.from(model.predict(far))).toEqual([1, 1, 1]);
  });

  test("reproducible and refittable", () => {
    const { XTrain, XTest } = data();
    const model = make(name).fit(XTrain);
    const first = model.decisionFunction(XTest);
    expect(maxDifference(first, make(name).fit(XTrain).decisionFunction(XTest))).toBe(0);
    // Fitting other data in between must leave no trace.
    model.fit(new Matrix(50, 4, new RandomState(1).uniformArray(200)));
    expect(maxDifference(first, model.fit(XTrain).decisionFunction(XTest))).toBe(0);
  });

  test("accepts a RandomState instance", () => {
    make(name, { randomState: new RandomState(0) }).fit(data().XTrain);
  });

  test("clone, params and saving", () => {
    const { XTrain, XTest } = data();
    const model = make(name, { contamination: 0.2 });
    const before = model.getParams();
    model.fit(XTrain);
    expect(model.getParams()).toEqual(before);
    const copy = model.clone();
    expect(copy.getParams()).toEqual(before);
    expect(copy.isFitted).toBe(false);
    expect(copy.constructor).toBe(model.constructor);

    const text = JSON.stringify(model);
    const restored = loadModel<BaseNSA>(text);
    expect(restored.constructor).toBe(model.constructor);
    expect(restored.getParams()).toEqual(before);
    expect(maxDifference(restored.decisionFunction(XTest), model.decisionFunction(XTest))).toBe(0);
    expect(Array.from(restored.predict(XTest))).toEqual(Array.from(model.predict(XTest)));
    expect(maxDifference(restored.predictConfidence(XTest), model.predictConfidence(XTest))).toBe(
      0,
    );
    // An unfitted detector can be saved too.
    expect(loadModel<BaseNSA>(JSON.stringify(copy)).isFitted).toBe(false);
    // Saving twice gives the same text: nothing temporary is stored.
    expect(JSON.stringify(restored)).toBe(text);
  });

  test("every option has a default and is documented", () => {
    const params = new MODEL_CLASSES[name]!().params as Record<string, unknown>;
    const source = sourceOf(name);
    for (const [key, value] of Object.entries(params)) {
      expect(value, key).not.toBeUndefined();
      const declared = new RegExp(
        `@defaultValue[^\\n]*\\n(\\s*\\*[^\\n]*\\n)*\\s*\\*/\\n\\s*${key}\\?:`,
      );
      const inline = new RegExp(`@defaultValue[^\\n]*\\*/\\n\\s*${key}\\?:`);
      expect(declared.test(source) || inline.test(source), `${key} is documented`).toBe(true);
    }
    expect(() => make(name).setParams({ noSuchOption: 1 } as never)).toThrow(/noSuchOption/);
  });

  test("input validation", () => {
    const { XTrain } = data();
    expect(() => make(name).decisionFunction(XTrain)).toThrow(NotFittedError);
    expect(() => make(name).predict(XTrain)).toThrow(NotFittedError);
    const model = make(name).fit(XTrain);
    expect(() =>
      model.decisionFunction([
        [1, 1, 1],
        [1, 1, 1],
      ]),
    ).toThrow(/features/);
    expect(() => model.decisionFunction([[NaN, 0.0]])).toThrow(ValueError);
    expect(() => model.decisionFunction([] as number[][])).toThrow(ValueError);
    expect(() => model.decisionFunction([1, 2] as unknown as number[][])).toThrow(ValueError);
    expect(() =>
      make(name).fit([
        [NaN, 0.0],
        [1.0, 2.0],
      ]),
    ).toThrow(ValueError);
    expect(() => make(name).fit([[1, 2], [1]])).toThrow(ValueError);
    for (const value of [0, 0.6, -1, true, "auto"]) {
      expect(() => make(name, { contamination: value }).fit(XTrain)).toThrow(/contamination/);
    }
  });

  test.each([
    "one_row",
    "two_rows",
    "duplicates",
    "identical",
    "constant_column",
    "one_feature",
    "large_values",
    "collinear",
    "more_features_than_rows",
  ])("degenerate data: %s", (kind) => {
    const rng = new RandomState(0);
    const rand = (rows: number, cols: number): number[][] =>
      new Matrix(rows, cols, rng.uniformArray(rows * cols)).toArray();
    const cases: Record<string, () => number[][]> = {
      one_row: () => rand(1, 3),
      two_rows: () => rand(2, 3),
      duplicates: () => rand(3, 2).flatMap((row) => Array.from({ length: 10 }, () => row)),
      identical: () => Array.from({ length: 10 }, () => [1, 1, 1]),
      constant_column: () => rand(40, 2).map((row) => [...row, 1]),
      one_feature: () => rand(50, 1),
      large_values: () => rand(40, 2).map((row) => row.map((value) => value * 1e12)),
      collinear: () => Array.from({ length: 30 }, (_, i) => [i, i]),
      more_features_than_rows: () => rand(20, 40),
    };
    const X = cases[kind]!();
    const model = make(name).fit(X);
    expect(Array.from(model.decisionFunction(X)).every(Number.isFinite)).toBe(true);
    expect(Array.from(model.predictProba(X, "unify").data).every(Number.isFinite)).toBe(true);
  });
});
