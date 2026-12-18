/** Outlier-robust NSA inspired by immune suppression. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import type { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { median, quantile } from "../core/stats.js";
import { sphereMargin, type SelfSpace } from "../space.js";

/** Options of {@link ORNSA}. */
export interface ORNSAParams extends SphereParams {
  /**
   * Most isolated share of the training rows that may be outliers, in
   * (0, 1]. Rows are only treated as outliers if they are also far from the
   * rest.
   *
   * @defaultValue 0.05
   */
  outlierFraction?: number;
}

/**
 * Outlier-robust NSA with suppressing self detectors.
 *
 * Self samples are split into internal, boundary and outlier selves.
 * Detectors ignore the outliers, so a few bad training rows no longer carve
 * holes in the covered space. Boundary selves become suppressor detectors:
 * a sample is non-self only if a detector matches it and no suppressor does.
 *
 * Reference: G. Li, T. Li, J. Zeng and H. Li, "An outlier robust negative
 * selection algorithm inspired by immune suppression," Journal of
 * Computers, 2010.
 */
export class ORNSA extends BaseSphereNSA {
  declare readonly params: Required<ORNSAParams>;

  /**
   * One value per self sample: 0 for internal, 1 for boundary and 2 for
   * outlier selves. Set by `fit`.
   */
  declare selfType: Uint8Array;
  /**
   * Centers of the suppressor detectors, with radius `selfRadius`. Set by
   * `fit`.
   */
  declare suppressors: Matrix;

  constructor(params: ORNSAParams = {}) {
    super(withDefaults({ outlierFraction: 0.05 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const n = space.samples.rows;
    const isolation = space.neighborDistance(5);
    const limit = Math.max(
      quantile(isolation, 1 - this.params.outlierFraction),
      2.0 * median(isolation),
    );
    const outlier = Uint8Array.from(isolation, (value) => (value > limit ? 1 : 0));
    let outliers = 0;
    for (let i = 0; i < n; i++) outliers += outlier[i]!;
    const points = space.sample(rng, this.budget);

    // Distance to the nearest kept self, looking past flagged outliers.
    const k = Math.min(n, outliers + 1);
    const nearestKept = (queries: Matrix): { distance: Float64Array; index: Int32Array } => {
      const found = space.nearest(queries, k);
      const distance = new Float64Array(queries.rows);
      const index = new Int32Array(queries.rows);
      for (let i = 0; i < queries.rows; i++) {
        let first = 0;
        for (let s = 0; s < found.k; s++) {
          if (!outlier[found.indices[i * found.k + s]!]) {
            first = s;
            break;
          }
        }
        distance[i] = found.distances.data[i * found.k + first]!;
        index[i] = found.indices[i * found.k + first]!;
      }
      return { distance, index };
    };
    const size = nearestKept(points).distance;
    for (let i = 0; i < size.length; i++) size[i]! -= space.selfRadius;
    const { centers, radii } = this.mature(space, points, size);

    this.selfType = outlier.map((flag) => (flag ? 2 : 0));
    if (centers.rows > 0) {
      for (const boundary of nearestKept(centers).index) this.selfType[boundary] = 1;
    }
    this.suppressors = space.samples.filterRows(
      Array.from(this.selfType, (type, i) => !outlier[i] && type === 1),
    );
    return { centers, radii };
  }

  protected override score(Z: Matrix): Float64Array {
    const match = super.score(Z);
    const suppression = sphereMargin(
      Z,
      this.suppressors,
      new Float64Array(this.suppressors.rows).fill(this.space.selfRadius),
    );
    for (let i = 0; i < match.length; i++) match[i] = Math.min(match[i]!, -suppression[i]!);
    return match;
  }
}
