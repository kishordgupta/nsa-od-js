/** NSA with chaotic candidate generation. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link ChaoticNSA}. */
export interface ChaoticNSAParams extends SphereParams {
  /**
   * Rounds of chaotic local search.
   *
   * @defaultValue 10
   */
  optimizationIter?: number;
}

/**
 * Chaos-based NSA.
 *
 * Candidates follow the logistic map `x <- 4 x (1 - x)` in every dimension
 * instead of a random number generator. The map is ergodic, so the sequence
 * visits the whole box without repeating. Promising detectors are then
 * refined by a chaotic local search.
 *
 * Reference: I. Aydin, M. Karakose and E. Akin, "Chaotic-based hybrid
 * negative selection algorithm and its applications in fault and anomaly
 * detection," Expert Systems with Applications, 2010.
 */
export class ChaoticNSA extends BaseSphereNSA {
  declare readonly params: Required<ChaoticNSAParams>;

  constructor(params: ChaoticNSAParams = {}) {
    super(withDefaults({ optimizationIter: 10 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { optimizationIter } = this.params;
    const d = space.nFeatures;
    const budget = this.budget;
    const state = rng.uniformArray(d, 0.05, 0.95);
    const length = budget + optimizationIter;
    const orbit = new Matrix(length, d);
    for (let i = 0; i < length; i++) {
      for (let k = 0; k < d; k++) {
        let value = 4.0 * state[k]! * (1.0 - state[k]!);
        // Guard the two fixed points that floating point can reach.
        if (value < 1e-12 || value > 1 - 1e-12) value = 0.345678;
        state[k] = value;
      }
      orbit.setRow(i, state);
    }
    // The map favours the borders; this change of variable undoes that.
    const points = new Matrix(budget, d);
    for (let i = 0; i < orbit.data.length; i++) {
      orbit.data[i] = (2.0 / Math.PI) * Math.asin(Math.sqrt(orbit.data[i]!));
      if (i < points.data.length) {
        const k = i % d;
        points.data[i] = space.low[k]! + orbit.data[i]! * (space.high[k]! - space.low[k]!);
      }
    }
    const { centers, radii } = this.mature(space, points);
    for (let wave = budget; wave < length; wave++) {
      const shift = orbit.row(wave);
      const moved = new Matrix(centers.rows, d);
      for (let i = 0; i < centers.rows; i++) {
        for (let k = 0; k < d; k++) {
          moved.data[i * d + k] =
            centers.data[i * d + k]! + (shift[(k + d - 1) % d]! - 0.5) * radii[i]!;
        }
      }
      const clipped = space.clip(moved);
      const size = space.clearance(clipped);
      for (let i = 0; i < centers.rows; i++) {
        if (size[i]! > radii[i]!) {
          centers.setRow(i, clipped.row(i));
          radii[i] = size[i]!;
        }
      }
    }
    return { centers, radii };
  }
}
