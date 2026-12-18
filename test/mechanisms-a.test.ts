/**
 * Each detector must do what its name and documentation say.
 *
 * Ported from `tests/test_mechanisms.py` and `tests/test_learning.py` of the
 * Python package: the tests of BoundaryVDetector, IVRNSA, RENNSA, BIORVNSA,
 * DENSA, NSNAD, NSSAC, AntigenNSA, ODNSA and of the V-detector they build on.
 */
import { describe, expect, test } from "vitest";
import { distance } from "../src/core/array.js";
import { ValueError } from "../src/core/errors.js";
import { Matrix } from "../src/core/matrix.js";
import { RandomState } from "../src/core/random.js";
import { AntigenNSA } from "../src/models/antigen-nsa.js";
import { BIORVNSA } from "../src/models/biorv-nsa.js";
import { BoundaryVDetector } from "../src/models/boundary-v-detector.js";
import { DENSA, ellipsoidDistance } from "../src/models/densa.js";
import { IVRNSA } from "../src/models/iv-rnsa.js";
import { NSNAD } from "../src/models/nsnad.js";
import { NSSAC } from "../src/models/nssac.js";
import { ODNSA } from "../src/models/od-nsa.js";
import { overlap, RENNSA } from "../src/models/reduced-overlap-nsa.js";
import { VDetector } from "../src/models/v-detector.js";
import { estimateCoverage } from "../src/space.js";
import { data, moons, share } from "./helpers.js";

function mean(values: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i]!;
  return total / values.length;
}

describe("V-detector", () => {
  test("stops once the coverage is certified", () => {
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
    const [low, high] = [5, 100].map((nDetectors) =>
      estimateCoverage(new VDetector({ nDetectors, randomState: 0 }).fit(moons()), 2048, 0),
    );
    expect(high!).toBeGreaterThan(low!);
  });
});

test("IVRNSA skips tolerance checks", () => {
  const model = new IVRNSA({ randomState: 0 }).fit(moons());
  expect(model.nSkipped).toBeGreaterThan(5 * model.nToleranceChecks);
});

test("the boundary-aware detector gets closer to self", () => {
  const plain = new VDetector({ randomState: 0 }).fit(moons());
  const aware = new BoundaryVDetector({ randomState: 0 }).fit(moons());
  expect(aware.boundarySelf.length).toBe(aware.space.size);
  expect(share(aware.boundarySelf)).toBeGreaterThan(0);
  expect(share(aware.boundarySelf)).toBeLessThan(1);
  expect(estimateCoverage(aware, 2048, 0)).toBeGreaterThanOrEqual(
    estimateCoverage(plain, 2048, 0) - 0.02,
  );
  const gap = aware.space.nearestDistance(aware.detectors);
  const closest = Math.min(...Array.from(gap, (value, j) => value - aware.detectorRadii[j]!));
  expect(closest).toBeLessThan(aware.space.selfRadius / 2);
});

test.each([
  ["RENNSA", RENNSA],
  ["BIORVNSA", BIORVNSA],
])("the overlap limit holds: %s", (_, Class) => {
  const model = new Class({ maxOverlap: 0.3, randomState: 0 }).fit(moons());
  const radii = model.detectorRadii;
  let worst = 0;
  for (let i = 0; i < model.detectorCount; i++) {
    for (let j = 0; j < model.detectorCount; j++) {
      if (i === j) continue;
      const gap = distance(model.detectors.row(i), model.detectors.row(j));
      worst = Math.max(worst, overlap(gap, radii[i]!, radii[j]!));
    }
  }
  expect(model.detectorCount).toBeGreaterThan(1);
  expect(worst).toBeLessThanOrEqual(0.3 + 1e-9);
});

test("overlap is the penetration depth relative to the smaller diameter", () => {
  expect(overlap(3, 1, 1)).toBe(0);
  expect(overlap(2, 1, 1)).toBe(0);
  expect(overlap(1, 1, 1)).toBe(0.5);
  expect(overlap(0.5, 2, 0.5)).toBe(1);
  expect(overlap(0, 2, 0.5)).toBe(1);
});

test("the ellipsoid distance matches sampling", () => {
  const axes = [0.3, 1.0];
  const points = Matrix.from([
    [1.0, 1.0],
    [0.0, 2.0],
    [0.1, 0.1],
  ]);
  const steps = 200001;
  const expected = [0, 1].map((p) => {
    let best = Infinity;
    for (let i = 0; i < steps; i++) {
      const angle = (2 * Math.PI * i) / (steps - 1);
      const surface = [axes[0]! * Math.cos(angle), axes[1]! * Math.sin(angle)];
      best = Math.min(best, distance(surface, points.row(p)));
    }
    return best;
  });
  const result = ellipsoidDistance(points, axes);
  for (const p of [0, 1]) {
    // The tolerance of `numpy.allclose(..., atol=1e-6)`.
    expect(Math.abs(result[p]! - expected[p]!)).toBeLessThanOrEqual(
      1e-6 + 1e-5 * Math.abs(expected[p]!),
    );
  }
  expect(result[2]).toBe(-1);
});

test("DENSA detectors stay outside the mixture", () => {
  const model = new DENSA({ randomState: 0 }).fit(moons());
  const d = model.detectors.cols;
  expect(model.ellipsoids.length).toBeGreaterThan(0);
  expect(model.ellipsoids.length).toBeLessThanOrEqual(model.mixture.means.rows);
  for (const { mean: center, vectors, axes } of model.ellipsoids) {
    // Detector centers in the coordinates of the ellipsoid.
    const local = new Matrix(model.detectorCount, d);
    for (let i = 0; i < model.detectorCount; i++) {
      for (let k = 0; k < d; k++) {
        const offset = model.detectors.get(i, k) - center[k]!;
        for (let c = 0; c < d; c++) local.data[i * d + c]! += offset * vectors.get(k, c);
      }
    }
    const gap = ellipsoidDistance(local, axes);
    for (let i = 0; i < model.detectorCount; i++) {
      expect(model.detectorRadii[i]!).toBeLessThanOrEqual(gap[i]! + 1e-9);
    }
  }
});

test("antigen density moves detectors towards self", () => {
  const meanGap = (densityWeight: number): number => {
    const model = new AntigenNSA({ densityWeight, nDetectors: 40, randomState: 0 }).fit(moons());
    return mean(model.space.nearestDistance(model.detectors));
  };
  expect(meanGap(1.0)).toBeLessThan(meanGap(0.0));
});

test("the ODNSA cost decreases", () => {
  const history = new ODNSA({ randomState: 0 }).fit(moons()).costHistory;
  expect(history.length).toBeGreaterThan(0);
  for (let i = 1; i < history.length; i++) {
    expect(history[i]! - history[i - 1]!).toBeLessThanOrEqual(1e-12);
  }
});

test("NSNAD drops redundant and constant features", () => {
  const rng = new RandomState(0);
  const base = rng.normalMatrix(200, 4);
  const noise = rng.normalArray(200);
  const X = new Matrix(200, 6);
  for (let i = 0; i < 200; i++) {
    X.setRow(i, [...base.row(i), base.get(i, 0) + 1e-3 * noise[i]!, 1]);
  }
  const model = new NSNAD({ featureSubsample: 4 / 6, randomState: 0 }).fit(X);
  const kept = new Set(model.featureIndices);
  expect(kept.size).toBe(4);
  expect(kept.has(5)).toBe(false);
  expect(Number(kept.has(0)) + Number(kept.has(4))).toBe(1);
});

describe("NSSAC", () => {
  test("partialFit validates the labels", () => {
    const X = data().XTrain;
    const model = new NSSAC({ randomState: 0 }).fit(X);
    expect(() => model.partialFit(X, [0])).toThrow(ValueError);
    expect(() => model.partialFit(X, [0])).toThrow(/0 or 1/);
  });

  test("resizes and moves detectors", () => {
    const rng = new RandomState(0);
    const model = new NSSAC({ randomState: 0 }).fit(data().XTrain);
    model.partialFit(rng.normalMatrix(100, 2, 0, 0.3));
    expect(model.nResized).toBeGreaterThan(0);
    const gap = model.space.clearance(model.detectors);
    for (let j = 0; j < model.detectorCount; j++) {
      expect(model.detectorRadii[j]!).toBeLessThanOrEqual(gap[j]! + 1e-9);
    }
  });
});
