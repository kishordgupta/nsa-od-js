/** The base class must agree with PyOD's, which defines the contract. */
import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { BaseDetector, RandomState, type MatrixLike } from "../src/index.js";
import { maxDifference } from "./helpers.js";

/** Scores a sample by its first feature. */
class Scores extends BaseDetector {
  fit(X: MatrixLike): this {
    this.decisionScores = this.decisionFunction(X);
    this.processDecisionScores();
    return this;
  }

  decisionFunction(X: MatrixLike): Float64Array {
    return Float64Array.from(X as number[][], (row) => row[0]!);
  }
}

type Reference = {
  X: number[];
  new: number[];
  cases: {
    contamination: number;
    threshold: number;
    labels: number[];
    predict: number[];
    linear: number[][];
    unify: number[][];
    confidence: number[];
  }[];
};

const column = (values: number[]): number[][] => values.map((value) => [value]);

test("matches PyOD", () => {
  // Values computed with pyod.models.base.BaseDetector; see scripts/parity.
  const reference = JSON.parse(
    readFileSync(new URL("./fixtures/pyod-base.json", import.meta.url), "utf8"),
  ) as Reference;
  expect(reference.cases).toHaveLength(3);
  for (const item of reference.cases) {
    const model = new Scores({ contamination: item.contamination }).fit(column(reference.X));
    const fresh = column(reference.new);
    expect(model.threshold).toBeCloseTo(item.threshold, 12);
    expect(Array.from(model.labels)).toEqual(item.labels);
    expect(Array.from(model.predict(fresh))).toEqual(item.predict);
    expect(maxDifference(model.predictProba(fresh).data, item.linear.flat())).toBeLessThan(1e-9);
    expect(maxDifference(model.predictProba(fresh, "unify").data, item.unify.flat())).toBeLessThan(
      1e-9,
    );
    expect(maxDifference(model.predictConfidence(fresh), item.confidence)).toBeLessThan(1e-9);
  }
});

test("threshold object", () => {
  const X = column(Array.from(new RandomState(0).uniformArray(100)));
  const threshold = {
    eval: (scores: Float64Array) => scores.map((score) => (score > 0.8 ? 1 : 0)),
  };
  const model = new Scores({ contamination: threshold }).fit(X);
  const expected = X.map((row) => (row[0]! > 0.8 ? 1 : 0));
  expect(Array.from(model.labels)).toEqual(expected);
  expect(Array.from(model.predict(X))).toEqual(expected);
  expect(model.predictConfidence(X)).toHaveLength(100);
});

test("tied scores", () => {
  const model = new Scores().fit(column(new Array<number>(20).fill(0)));
  expect(Array.from(model.labels).some(Boolean)).toBe(false);
  for (const method of ["linear", "unify"] as const) {
    expect(Array.from(model.predictProba([[0.0], [1.0]], method).data).every(Number.isFinite)).toBe(
      true,
    );
  }
});

test("fitPredict and errors", () => {
  const X = column(Array.from(new RandomState(0).uniformArray(50)));
  const model = new Scores();
  expect(model.isFitted).toBe(false);
  expect(Array.from(model.fitPredict(X))).toEqual(Array.from(model.labels));
  expect(model.isFitted).toBe(true);
  expect(() => model.predictProba(X, "magic" as never)).toThrow(/method/);
  expect(() => new Scores().predict(X)).toThrow(/not fitted/);
});
