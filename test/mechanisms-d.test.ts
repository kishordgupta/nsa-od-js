/**
 * Each detector must do what its name and documentation say.
 *
 * Ported from `tests/test_mechanisms.py` and `tests/test_learning.py` of
 * the Python package: the tests of VORNSA, ORNSA, FtNSA, CBNSA, PRR2NSA,
 * HCRNSA, CNSA, MNSA, HNSAIDSA and NSAII.
 */
import { describe, expect, test } from "vitest";
import { cdist } from "../src/core/array.js";
import { ValueError } from "../src/core/errors.js";
import { Matrix } from "../src/core/matrix.js";
import { RandomState } from "../src/core/random.js";
import { CBNSA } from "../src/models/cb-nsa.js";
import { CNSA } from "../src/models/clustered-nsa.js";
import { FtNSA } from "../src/models/ft-nsa.js";
import { HCRNSA } from "../src/models/hc-rnsa.js";
import { HNSAIDSA } from "../src/models/hnsa-idsa.js";
import { MNSA } from "../src/models/mnsa.js";
import { NSAII } from "../src/models/nsa-ii.js";
import { ORNSA } from "../src/models/or-nsa.js";
import { PRR2NSA } from "../src/models/prr2-nsa.js";
import { VDetector } from "../src/models/v-detector.js";
import { growBall } from "../src/models/vor-nsa.js";
import { estimateCoverage } from "../src/space.js";
import { data, moons, share } from "./helpers.js";

function mean(values: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i]!;
  return total / values.length;
}

/** Smallest value of each row. */
function rowMin(values: Matrix): number[] {
  return Array.from({ length: values.rows }, (_, i) =>
    values.row(i).reduce((a, b) => Math.min(a, b)),
  );
}

/** For each sample, how far it is outside the nearest ball (negative when inside). */
function outsideBalls(samples: Matrix, centers: Matrix, radii: ArrayLike<number>): number[] {
  const gap = cdist(samples, centers);
  for (let i = 0; i < gap.rows; i++) {
    for (let j = 0; j < gap.cols; j++) gap.set(i, j, gap.get(i, j) - radii[j]!);
  }
  return rowMin(gap);
}

/** The training rows of `data()` followed by 20 known attacks between its clusters. */
function labelled(): { X: Matrix; y: number[]; attacks: Matrix; XTrain: Matrix } {
  const { XTrain } = data();
  const attacks = new RandomState(0).normalMatrix(20, 2, 0, 0.15);
  const X = Matrix.vstack([XTrain, attacks]);
  const y = [...Array<number>(XTrain.rows).fill(0), ...Array<number>(20).fill(1)];
  return { X, y, attacks, XTrain };
}

test.each([2, 3, 6])("grown balls end at Voronoi vertices (%i dimensions)", (d) => {
  const rng = new RandomState(0);
  const sites = new Matrix(30, d, rng.uniformArray(30 * d));
  const low = new Float64Array(d).fill(-0.5);
  const high = new Float64Array(d).fill(1.5);
  const starts = new Matrix(20, d, rng.uniformArray(20 * d, -0.5, 1.5));
  for (let s = 0; s < starts.rows; s++) {
    const vertex = growBall(starts.row(s), sites, low, high, rng);
    const distance = cdist(Matrix.from([vertex]), sites).row(0);
    const nearest = distance.reduce((a, b) => Math.min(a, b));
    const equidistant = distance.filter((value) => value < nearest + 1e-7).length;
    const onFaces = vertex.filter(
      (value, k) => value < low[k]! + 1e-9 || value > high[k]! - 1e-9,
    ).length;
    // A vertex is fixed by d + 1 sites, or by a face for each missing one.
    expect(equidistant + onFaces).toBeGreaterThanOrEqual(d + 1);
  }
});

test("ORNSA ignores outliers but protects the boundary", () => {
  const X = Matrix.vstack([data().XTrain, Matrix.from([[0.0, 0.0]])]);
  const model = new ORNSA({ randomState: 0 }).fit(X);
  expect(model.selfType[model.selfType.length - 1]).toBe(2);
  expect(model.selfType.includes(1)).toBe(true);
  expect(model.isNonself([[0.0, 0.0]])[0]).toBe(true);
  expect(new VDetector({ randomState: 0 }).fit(X).isNonself([[0.0, 0.0]])[0]).toBe(false);
});

test("further training reduces the self samples", () => {
  const { XTrain } = data();
  const model = new FtNSA({ randomState: 0 }).fit(XTrain);
  expect(model.selfDetectors.rows).toBeLessThan(XTrain.rows / 2);
  const gap = rowMin(cdist(model.space.samples, model.selfDetectors));
  expect(Math.max(...gap)).toBeLessThanOrEqual(model.selfDetectorRadius);
});

describe("self clusters", () => {
  test.each([
    ["CBNSA", CBNSA],
    ["PRR2NSA", PRR2NSA],
  ])("the cluster balls of %s contain self", (_, Class) => {
    const model = new Class({ nClusters: 8, randomState: 0 }).fit(moons());
    expect(model.clusterCenters.rows).toBe(8);
    const outside = outsideBalls(model.space.samples, model.clusterCenters, model.clusterRadii);
    expect(Math.max(...outside)).toBeLessThanOrEqual(1e-9);
  });

  test("the cluster balls contain self on large data", () => {
    const X = new RandomState(0).normalMatrix(2500, 2);
    const model = new CBNSA({ randomState: 0 }).fit(X);
    const outside = outsideBalls(model.space.samples, model.clusterCenters, model.clusterRadii);
    expect(outside.reduce((a, b) => Math.max(a, b))).toBeLessThanOrEqual(1e-9);
  });

  test("the hierarchy refines", () => {
    const sizes = new HCRNSA({ randomState: 0 }).fit(moons()).levelSizes;
    const balls = sizes.map(([count]) => count);
    expect(balls[0]).toBe(1);
    expect(balls).toEqual([...balls].sort((a, b) => a - b));
    expect(sizes[sizes.length - 1]![1]).toBeGreaterThan(0);
  });
});

// With few detectors, good placement must beat no optimisation.
test("optimisation improves small populations of CNSA", () => {
  const coverage = (iterations: number): number =>
    mean(
      [0, 1, 2, 3, 4].map((seed) =>
        estimateCoverage(
          new CNSA({ nDetectors: 8, optimizationIter: iterations, randomState: seed }).fit(moons()),
          2048,
          0,
        ),
      ),
    );
  expect(coverage(20)).toBeGreaterThan(coverage(1));
});

test("co-stimulation lowers alarms", () => {
  const X = moons();
  const points = new RandomState(0).uniformMatrix(500, X.columnMin(), X.columnMax());
  const alarms = [0.2, 1.0].map((costimulation) =>
    share(new MNSA({ costimulation, randomState: 0 }).fit(X).isNonself(points)),
  );
  expect(alarms[0]!).toBeGreaterThan(alarms[1]!);
});

describe.each([
  ["HNSAIDSA", HNSAIDSA],
  ["NSAII", NSAII],
])("%s", (_, Class) => {
  test("labelled anomalies are not self", () => {
    // Regression: 0.x added labelled attacks to the normal profile.
    const { X, y, attacks, XTrain } = labelled();
    const model = new Class({ randomState: 0 }).fit(X, y);
    expect(model.space.samples.rows).toBe(XTrain.rows);
    expect(model.decisionScores.length).toBe(X.rows);
    expect(share(model.isNonself(attacks))).toBeGreaterThan(0.9);
    expect(mean(model.decisionFunction(XTrain))).toBeLessThan(0);
  });

  test("label validation", () => {
    const X = data().XTrain;
    expect(() => new Class().fit(X, [0, 1])).toThrow(/lengths/);
    expect(() => new Class().fit(X, Array<number>(X.rows).fill(2))).toThrow(/0 .self. and 1/);
    expect(() => new Class().fit(X, Array<number>(X.rows).fill(1))).toThrow(/at least one self/);
    expect(() => new Class().fit(X, [0, 1])).toThrow(ValueError);
  });

  test("known attacks come first", () => {
    const { X, y } = labelled();
    const model = new Class({ randomState: 0 }).fit(X, y);
    expect(model.nKnownDetectors).toBeGreaterThan(0);
    expect(model.nKnownDetectors).toBeLessThan(model.detectorCount);
  });
});
