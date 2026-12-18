/** Grid-based real-valued NSA with ordered candidate filtering. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argsort, distance } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link GBRNSA}. */
export interface GBRNSAParams extends SphereParams {
  /**
   * Candidates sorted and filtered together.
   *
   * @defaultValue 64
   */
  batchSize?: number;
}

/**
 * Grid-based real-valued NSA with two filtering steps.
 *
 * Candidates are collected in small batches and processed from largest to
 * smallest. A candidate whose center is already covered is suppressed, and
 * an older detector lying entirely inside a new one is removed. Both steps
 * reduce redundant detectors without losing coverage.
 *
 * The published grid speeds up nearest-self queries. Here an exhaustive
 * search does that and returns the same distances.
 *
 * Reference: R. Zhang, T. Li and X. Xiao, "A real-valued negative selection
 * algorithm based on grid for anomaly detection," Abstract and Applied
 * Analysis, 2013.
 */
export class GBRNSA extends BaseSphereNSA {
  declare readonly params: Required<GBRNSAParams>;

  /** Candidates suppressed. Set by `fit`. */
  declare nSuppressed: number;
  /** Detectors removed. Set by `fit`. */
  declare nRemoved: number;

  constructor(params: GBRNSAParams = {}) {
    super(withDefaults({ batchSize: 64 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, batchSize } = this.params;
    const budget = this.budget;
    let centers: Float64Array[] = [];
    let radii: number[] = [];
    const result = (): Spheres => ({
      centers: Matrix.from(centers, space.nFeatures),
      radii: Float64Array.from(radii),
    });
    this.nSuppressed = 0;
    this.nRemoved = 0;
    for (let start = 0; start < budget; start += batchSize) {
      const points = space.sample(rng, Math.min(batchSize, budget - start));
      const size = space.clearance(points);
      for (const index of argsort(size, true)) {
        if (size[index]! <= 0) break;
        const point = points.row(index);
        const gap = centers.map((center) => distance(center, point));
        if (gap.some((value, i) => value <= radii[i]!)) {
          this.nSuppressed += 1;
          continue;
        }
        const keep = gap.map((value, i) => value + radii[i]! > size[index]!);
        this.nRemoved += keep.filter((flag) => !flag).length;
        centers = centers.filter((_, i) => keep[i]);
        radii = radii.filter((_, i) => keep[i]);
        centers.push(point.slice());
        radii.push(size[index]!);
        if (centers.length >= nDetectors) return result();
      }
    }
    return result();
  }
}
