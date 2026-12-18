/** The example of docs/extending.md, as a test. */
import { expect, test } from "vitest";
import {
  BaseSphereNSA,
  loadModel,
  registerModel,
  withDefaults,
  type RandomState,
  type SelfSpace,
  type SphereParams,
  type Spheres,
} from "../src/index.js";
import { data, maxDifference } from "./helpers.js";

interface LargestFirstParams extends SphereParams {
  /** Smallest radius a detector may have. @defaultValue 0.02 */
  minRadius?: number;
}

/** Tries the candidates with the most room first. */
class LargestFirstNSA extends BaseSphereNSA {
  declare readonly params: Required<LargestFirstParams>;

  constructor(params: LargestFirstParams = {}) {
    super(withDefaults({ minRadius: 0.02 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const candidates = space.sample(rng, this.budget);
    const radii = space.clearance(candidates).map((r) => (r >= this.params.minRadius ? r : 0));
    const order = Array.from(radii.keys()).sort((a, b) => radii[b]! - radii[a]!);
    return this.mature(
      space,
      candidates.selectRows(order),
      Float64Array.from(order, (i) => radii[i]!),
    );
  }
}

test("a detector written outside the package works", () => {
  registerModel("LargestFirstNSA", LargestFirstNSA);
  const { XTrain, XTest } = data();
  const model = new LargestFirstNSA({ randomState: 0, nDetectors: 32 }).fit(XTrain);
  expect(model.params.minRadius).toBe(0.02);
  expect(model.detectorCount).toBeGreaterThan(0);
  expect(model.detectorCount).toBeLessThanOrEqual(32);
  expect(Math.min(...model.detectorRadii)).toBeGreaterThanOrEqual(0.02);
  // Largest first.
  expect(model.detectorRadii[0]).toBe(Math.max(...model.detectorRadii));
  expect(Math.max(...model.decisionFunction(XTrain))).toBeLessThanOrEqual(1e-9);
  const restored = loadModel<LargestFirstNSA>(JSON.stringify(model));
  expect(restored).toBeInstanceOf(LargestFirstNSA);
  expect(maxDifference(restored.decisionFunction(XTest), model.decisionFunction(XTest))).toBe(0);
});
