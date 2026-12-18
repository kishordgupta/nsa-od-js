/** NSA-II: static self and non-self detectors. */

import type { SphereParams, Spheres } from "../base/nsa.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";
import { HNSAIDSA } from "./hnsa-idsa.js";

/** Options of {@link NSAII}. */
export interface NSAIIParams extends SphereParams {
  /**
   * Common non-self detector radius; `null` as in `RNSA`.
   *
   * @defaultValue null
   */
  radius?: number | null;
}

/**
 * Semi-supervised NSA with equal-radius self and non-self detectors.
 *
 * Differs from {@link HNSAIDSA} in using one static radius for every
 * non-self detector, random generation instead of clustering, and a vote:
 * the score is how strongly detectors of each kind respond on average, not
 * only the single best match.
 *
 * Pass `y` to `fit` with 0 for self and 1 for known non-self.
 *
 * The review below lists NSA-II as using self and non-self detectors of
 * static size with random generation, and gives no primary reference. This
 * class follows that description; the voting rule is our choice.
 *
 * Reference: K. D. Gupta and D. Dasgupta, "Negative selection algorithm
 * research and applications in the last decade: A review," IEEE
 * Transactions on Artificial Intelligence, 2022.
 */
export class NSAII extends HNSAIDSA {
  // This variant has no `nClusters`.
  declare readonly params: Required<NSAIIParams> & { nClusters: never };

  constructor(params: NSAIIParams = {}) {
    super(withDefaults({ radius: null }, params));
    delete (this.params as { nClusters?: number }).nClusters;
  }

  /** Number of nearest detectors of each kind that vote on a sample. */
  protected get votes(): number {
    return 3;
  }

  protected override generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors } = this.params;
    const radius = space.packingRadius(rng, nDetectors, this.params.radius);
    this.trainSelfDetectors(space);
    const tolerant = (points: Matrix): Matrix =>
      points.filterRows(Array.from(space.clearance(points), (value) => value >= radius));
    let known = this.nonselfSamples;
    if (known.rows > 0) {
      known = tolerant(known);
      known = known.selectRows(rng.permutation(known.rows)).sliceRows(0, nDetectors >> 1);
    }
    this.nKnownDetectors = known.rows;
    const points = tolerant(space.sample(rng, this.budget));
    const centers = Matrix.vstack([known, points], space.nFeatures).sliceRows(0, nDetectors);
    return { centers, radii: new Float64Array(centers.rows).fill(radius) };
  }

  protected override score(Z: Matrix): Float64Array {
    const d = Z.cols;
    /** `radius` minus the mean distance to the nearest `votes` centers. */
    const response = (centers: Matrix, radius: number): Float64Array => {
      const k = Math.min(this.votes, centers.rows);
      const out = new Float64Array(Z.rows);
      const nearest = new Float64Array(k);
      for (let i = 0; i < Z.rows; i++) {
        nearest.fill(Infinity);
        for (let j = 0; j < centers.rows; j++) {
          let total = 0;
          for (let c = 0; c < d; c++) total += (Z.data[i * d + c]! - centers.data[j * d + c]!) ** 2;
          const gap = Math.sqrt(total);
          if (!(gap < nearest[k - 1]!)) continue;
          let slot = k - 1;
          while (slot > 0 && nearest[slot - 1]! > gap) {
            nearest[slot] = nearest[slot - 1]!;
            slot--;
          }
          nearest[slot] = gap;
        }
        let total = 0;
        for (let s = 0; s < k; s++) total += nearest[s]!;
        out[i] = radius - total / k;
      }
      return out;
    };
    const match = response(this.detectors, this.detectorRadii[0]!);
    const normal = response(this.selfDetectors, this.selfDetectorRadius);
    for (let i = 0; i < match.length; i++) match[i]! -= normal[i]!;
    return match;
  }
}
