/**
 * The reference values were computed with scikit-learn 1.10.0
 * (`sklearn.feature_selection.f_classif`) on the data that `sample()`
 * builds.
 */
import { describe, expect, test } from "vitest";
import { ValueError } from "../../src/core/errors.js";
import { Matrix } from "../../src/core/matrix.js";
import { RandomState } from "../../src/core/random.js";
import { fClassif } from "../../src/ml/f-classif.js";

/** 30 rows in three classes; column 0 depends on the class. */
function sample(): { X: Matrix; y: number[] } {
  const X = new RandomState(1).normalMatrix(30, 5);
  const y = Array.from({ length: 30 }, (_, i) => i % 3);
  for (let i = 0; i < 30; i++) {
    X.set(i, 0, X.get(i, 0) + y[i]!);
    // Constant within every class.
    X.set(i, 3, 2 * y[i]!);
    // Constant.
    X.set(i, 4, 1.5);
  }
  return { X, y };
}

function expectRelative(actual: number, expected: number, tolerance = 1e-9): void {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance * Math.abs(expected));
}

describe("fClassif", () => {
  test("three classes match scikit-learn", () => {
    const { X, y } = sample();
    const { f, pValues } = fClassif(X, y);
    expect(f.length).toBe(5);
    expectRelative(f[0]!, 11.456113456402443);
    expectRelative(f[1]!, 1.491121596474751);
    expectRelative(f[2]!, 0.8445248036793317);
    expectRelative(pValues[0]!, 0.0002498141483431908, 1e-8);
    expectRelative(pValues[1]!, 0.24307772459275145, 1e-8);
    expectRelative(pValues[2]!, 0.44080106643922107, 1e-8);
  });

  test("features without variance within the classes", () => {
    const { X, y } = sample();
    const { f, pValues } = fClassif(X, y);
    // The class means differ: a perfect separation.
    expect(f[3]).toBe(Infinity);
    expect(pValues[3]).toBe(0);
    // The feature is constant: it says nothing.
    expect(f[4]).toBeNaN();
    expect(pValues[4]).toBeNaN();
  });

  test("two classes given as a mask match scikit-learn", () => {
    const { X, y } = sample();
    const mask = Uint8Array.from(y, (value) => (value === 0 ? 1 : 0));
    const { f, pValues } = fClassif(X.selectColumns([0, 1, 2]), mask);
    expectRelative(f[0]!, 12.927032712342069);
    expectRelative(f[1]!, 0.0005098723217707378, 1e-7);
    expectRelative(f[2]!, 0.002691641236506881, 1e-7);
    expectRelative(pValues[0]!, 0.0012289305429361473, 1e-8);
    expectRelative(pValues[1]!, 0.9821451686856574, 1e-8);
    expectRelative(pValues[2]!, 0.9589918573533782, 1e-8);
    const flags = fClassif(
      X.selectColumns([0, 1, 2]),
      y.map((value) => value === 0),
    );
    expect(Array.from(flags.f)).toEqual(Array.from(f));
  });

  test("the number of labels must match the number of rows", () => {
    const { X } = sample();
    expect(() => fClassif(X, [0, 1])).toThrow(ValueError);
  });
});
