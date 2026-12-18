/** NSA that limits the overlap between detectors. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argsort, distancesTo, take } from "../core/array.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link RENNSA}. */
export interface RENNSAParams extends SphereParams {
  /**
   * Largest allowed pairwise overlap, in (0, 1].
   *
   * @defaultValue 0.4
   */
  maxOverlap?: number;
}

/**
 * Reduced-overlap NSA.
 *
 * The overlap of two detectors is how deep they interpenetrate relative to
 * the smaller diameter: 0 when separate, 1 when one contains the other.
 * Candidates are accepted from largest to smallest, and only while their
 * overlap with every accepted detector is at most `maxOverlap`.
 *
 * Reference: Y. Ren, X. Wang and C. Zhang, "A novel fault diagnosis method
 * based on improved negative selection algorithm," IEEE Transactions on
 * Instrumentation and Measurement, 2020.
 */
export class RENNSA extends BaseSphereNSA {
  declare readonly params: Required<RENNSAParams>;

  constructor(params: RENNSAParams = {}) {
    super(withDefaults({ maxOverlap: 0.4 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, maxOverlap } = this.params;
    const drawn = space.sample(rng, this.budget);
    const clearance = space.clearance(drawn);
    const order = argsort(clearance, true);
    const points = drawn.selectRows(order);
    const radii = take(clearance, order);
    const allowed = Uint8Array.from(radii, (value) => (value > 0 ? 1 : 0));
    const chosen: number[] = [];
    for (let index = 0; index < points.rows; index++) {
      if (chosen.length >= nDetectors) break;
      if (!allowed[index]) continue;
      chosen.push(index);
      const gap = distancesTo(points, points.row(index));
      for (let other = 0; other < points.rows; other++) {
        if (!(overlap(gap[other]!, radii[index]!, radii[other]!) <= maxOverlap)) allowed[other] = 0;
      }
    }
    return { centers: points.selectRows(chosen), radii: take(radii, chosen) };
  }
}

/** Penetration depth of two spheres relative to the smaller diameter, in [0, 1]. */
export function overlap(gap: number, radiusA: number, radiusB: number): number {
  const smaller = Math.max(Math.min(radiusA, radiusB), 1e-12);
  const depth = (radiusA + radiusB - gap) / (2 * smaller);
  return depth < 0 ? 0 : depth > 1 ? 1 : depth;
}
