/** Local outlier factor against scikit-learn 1.10 `LocalOutlierFactor`. */
import { expect, test } from "vitest";
import { Matrix } from "../../src/core/matrix.js";
import { RandomState } from "../../src/core/random.js";
import { fitLof, lofScoreSamples } from "../../src/ml/lof.js";
import { maxDifference } from "../helpers.js";

const X = Matrix.from([
  [0.1, 0.2],
  [0.15, 0.22],
  [0.12, 0.31],
  [0.2, 0.18],
  [0.9, 0.85],
  [0.88, 0.8],
  [0.95, 0.91],
  [0.5, 0.5],
  [0.11, 0.26],
  [0.84, 0.92],
  [0.17, 0.29],
  [0.91, 0.79],
]);
const Q = Matrix.from([
  [0.14, 0.24],
  [0.5, 0.1],
  [0.9, 0.9],
  [2.0, -1.0],
]);

test("matches scikit-learn on a small data set", () => {
  // lof = LocalOutlierFactor(n_neighbors=3, novelty=True).fit(X)
  const model = fitLof(X, 3);
  expect(model.nNeighbors).toBe(3);
  // lof.negative_outlier_factor_
  const expected = [
    -0.8772035662569815, -1.0695157487126188, -0.8915488945403992, -1.125574718324273,
    -1.1461517497026594, -0.9438855725596224, -0.9438855725596224, -5.1052547874336165,
    -1.0587441471828696, -0.9982516572832495, -0.9250763314903733, -0.9574949391182058,
  ];
  expect(maxDifference(model.negativeOutlierFactor, expected)).toBeLessThan(1e-13);
  // lof.score_samples(Q)
  const scores = [-0.8795184835636835, -4.048139109149279, -0.9438855725596224, -14.44387354396182];
  expect(maxDifference(lofScoreSamples(model, Q), scores)).toBeLessThan(1e-13);
});

test("matches scikit-learn with 20 neighbours", () => {
  // X2 = np.random.RandomState(1).uniform(size=(60, 3))
  // Q2 = np.random.RandomState(2).uniform(-0.5, 1.5, size=(5, 3))
  const X2 = new RandomState(1).uniformMatrix(60, [0, 0, 0], [1, 1, 1]);
  const Q2 = new RandomState(2).uniformMatrix(5, [-0.5, -0.5, -0.5], [1.5, 1.5, 1.5]);
  // lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X2)
  const model = fitLof(X2);
  expect(model.nNeighbors).toBe(20);
  // lof.negative_outlier_factor_[:6] and its sum
  const head = [
    -0.9910089064649836, -1.078159607979923, -0.9996398615129127, -0.9778087762398965,
    -1.009003457378343, -0.9695659180922046,
  ];
  expect(maxDifference(model.negativeOutlierFactor.slice(0, 6), head)).toBeLessThan(1e-13);
  const total = model.negativeOutlierFactor.reduce((a, b) => a + b, 0);
  expect(Math.abs(total - -61.260268249545376)).toBeLessThan(1e-11);
  // lof.score_samples(Q2)
  const scores = [
    -1.2156598929880844, -1.0039328522062394, -1.0992964374412737, -1.0053405713021921,
    -1.3291765054074454,
  ];
  expect(maxDifference(lofScoreSamples(model, Q2), scores)).toBeLessThan(1e-13);
});

test("uses at most n - 1 neighbours", () => {
  // LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X[:5])
  const model = fitLof(X.sliceRows(0, 5), 20);
  expect(model.nNeighbors).toBe(4);
  const expected = [
    -0.9877868762686532, -1.0039486341301485, -1.0136565036274567, -1.0072641128407789,
    -0.987786876268653,
  ];
  expect(maxDifference(model.negativeOutlierFactor, expected)).toBeLessThan(1e-12);
  const scores = lofScoreSamples(model, Q.sliceRows(0, 2));
  expect(maxDifference(scores, [-0.9877868762686531, -0.9877868762686532])).toBeLessThan(1e-12);
});

test("rejects input it cannot use", () => {
  expect(() => fitLof(X.sliceRows(0, 1))).toThrow(/at least 2 samples/);
  expect(() => fitLof(X, 0)).toThrow(/positive integer/);
});
