/**
 * Each detector must do what its name and documentation say.
 *
 * Ported from `tests/test_mechanisms.py` of the Python package: the tests
 * of RNSA, RRNSA, OptimizedNSA, EvoSeedRNSA, NSADE, NSAPSO, GANSA,
 * ClonalNSA and IORNSA.
 */
import { describe, expect, test } from "vitest";
import { ClonalNSA } from "../src/models/clonal-nsa.js";
import { EvoSeedRNSA } from "../src/models/evo-seed-rnsa.js";
import { GANSA } from "../src/models/ga-nsa.js";
import { IORNSA } from "../src/models/io-rnsa.js";
import { NSADE } from "../src/models/nsa-de.js";
import { NSAPSO } from "../src/models/nsa-pso.js";
import { OptimizedNSA } from "../src/models/optimized-nsa.js";
import { RNSA } from "../src/models/rnsa.js";
import { RRNSA } from "../src/models/rrnsa.js";
import { estimateCoverage } from "../src/space.js";
import { moons } from "./helpers.js";

function mean(values: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i]!;
  return total / values.length;
}

describe("fixed-radius detectors", () => {
  test("RNSA uses one radius", () => {
    const model = new RNSA({ radius: 0.1, nDetectors: 40, randomState: 0 }).fit(moons());
    expect(model.detectorRadii.length).toBeGreaterThan(0);
    for (const radius of model.detectorRadii) expect(Math.abs(radius - 0.1)).toBeLessThan(1e-6);
  });

  test.each([
    ["RRNSA", RRNSA],
    ["OptimizedNSA", OptimizedNSA],
  ])("annealing reduces the overlap of %s", (_, Class) => {
    const [before, after] = new Class({ randomState: 0 }).fit(moons()).energy;
    expect(after).toBeLessThan(before);
  });

  test("RRNSA estimates the number of detectors", () => {
    const model = new RRNSA({ radius: 0.4, nDetectors: 500, randomState: 0 }).fit(moons());
    expect(model.detectorCount).toBeLessThan(100);
    expect(model.nonselfFraction).toBeGreaterThan(0);
    expect(model.nonselfFraction).toBeLessThan(1);
  });
});

describe("optimised detectors", () => {
  test("evolution never loses the best", () => {
    const model = new EvoSeedRNSA({ optimizationIter: 8, randomState: 0 }).fit(moons());
    const history = model.fitnessHistory;
    expect(history.length).toBe(9);
    for (let i = 1; i < history.length; i++) {
      expect(history[i]!).toBeGreaterThanOrEqual(history[i - 1]!);
    }
    expect(history[history.length - 1]!).toBeGreaterThan(history[0]!);
  });

  // With few detectors, good placement must beat no optimisation.
  test.each([
    ["NSADE", NSADE],
    ["NSAPSO", NSAPSO],
    ["GANSA", GANSA],
    ["ClonalNSA", ClonalNSA],
  ])("optimisation improves small populations of %s", (_, Class) => {
    const coverage = (iterations: number): number =>
      mean(
        [0, 1, 2, 3, 4].map((seed) =>
          estimateCoverage(
            new Class({ nDetectors: 8, optimizationIter: iterations, randomState: seed }).fit(
              moons(),
            ),
            2048,
            0,
          ),
        ),
      );
    expect(coverage(20)).toBeGreaterThan(coverage(1));
  });

  test("IORNSA layers go from far to near", () => {
    const model = new IORNSA({ randomState: 0 }).fit(moons());
    const sizes = model.levelSizes;
    expect(sizes.reduce((a, b) => a + b, 0)).toBe(model.detectorCount);
    const last = sizes[sizes.length - 1]!;
    expect(last).toBeGreaterThan(0);
    const radii = model.detectorRadii;
    expect(mean(radii.slice(radii.length - last))).toBeLessThan(mean(radii.slice(0, sizes[0]!)));
  });
});
