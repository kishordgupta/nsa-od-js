/** Improved variable-radius NSA with a coverage check before tolerance. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { concat, distancesTo } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import type { RandomState } from "../core/random.js";
import { sphereMargin, type SelfSpace } from "../space.js";

/** Options of {@link IVRNSA}. It adds none to those of every sphere detector. */
export type IVRNSAParams = SphereParams;

/**
 * Variable-radius NSA that skips tolerance checks for covered space.
 *
 * A candidate is first compared with the mature detectors. Only candidates
 * outside all of them go through the costly comparison with self. A new
 * detector also removes older detectors that it contains entirely.
 *
 * Reference: P. Wu and X. Zheng, "An improved variable-radius real-valued
 * negative selection algorithm," Journal of Information and Computational
 * Science, 2012.
 */
export class IVRNSA extends BaseSphereNSA {
  declare readonly params: Required<IVRNSAParams>;

  /** Candidates compared with the self set. Set by `fit`. */
  declare nToleranceChecks: number;
  /**
   * Candidates rejected by mature detectors without that comparison. Set by
   * `fit`.
   */
  declare nSkipped: number;

  /** Number of candidates drawn at a time. */
  protected get block(): number {
    return 32;
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors } = this.params;
    let centers = Matrix.empty(space.nFeatures);
    let radii: Float64Array = new Float64Array(0);
    this.nToleranceChecks = 0;
    this.nSkipped = 0;
    for (let spent = 0; spent < this.budget; spent += this.block) {
      const points = space.sample(rng, this.block);
      const margin = sphereMargin(points, centers, radii);
      const fresh = points.filterRows(Array.from(margin, (value) => value < 0));
      this.nSkipped += points.rows - fresh.rows;
      this.nToleranceChecks += fresh.rows;
      const clearance = space.clearance(fresh);
      for (let i = 0; i < fresh.rows; i++) {
        const radius = clearance[i]!;
        if (radius <= 0) continue;
        const gap = distancesTo(centers, fresh.row(i));
        if (gap.some((value, j) => value <= radii[j]!)) continue;
        // Older detectors inside the new one are dropped.
        const keep = Array.from(gap, (value, j) => value + radii[j]! > radius);
        centers = Matrix.vstack([centers.filterRows(keep), fresh.sliceRows(i, i + 1)]);
        radii = concat(
          radii.filter((_, j) => keep[j]),
          [radius],
        );
        if (centers.rows >= nDetectors) return { centers, radii };
      }
    }
    return { centers, radii };
  }
}
