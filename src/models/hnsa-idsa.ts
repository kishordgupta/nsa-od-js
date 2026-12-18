/** Hybrid NSA trained on both self and known non-self samples. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argmax, concat, distancesTo, uniqueRows } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { kmeans } from "../ml/kmeans.js";
import { greedyCover, sphereMargin, type SelfSpace } from "../space.js";

/** Options of {@link HNSAIDSA}. */
export interface HNSAIDSAParams extends SphereParams {
  /**
   * Maximum number of detectors built from known non-self samples.
   *
   * @defaultValue 12
   */
  nClusters?: number;
}

/**
 * Hybrid NSA with normal and abnormal detectors (semi-supervised).
 *
 * Normal detectors cover the self region. Abnormal detectors come from two
 * sources: clusters of known attacks, when labels are given, and ordinary
 * negative selection for attacks not seen before. A sample takes the side
 * whose detectors match it more strongly.
 *
 * Pass `y` to `fit` with 0 for self and 1 for known non-self. Without `y`
 * every row is treated as self.
 *
 * Reference: R. Chikh and S. Chikhi, "A new negative selection algorithm
 * for adaptive network intrusion detection system," International Journal
 * of Information Security and Privacy, 2014.
 */
export class HNSAIDSA extends BaseSphereNSA {
  declare readonly params: Required<HNSAIDSAParams>;

  /** Centers of the normal detectors. Set by `fit`. */
  declare selfDetectors: Matrix;
  /** Common radius of the normal detectors. Set by `fit`. */
  declare selfDetectorRadius: number;
  /**
   * Detectors built from labelled non-self. They come first in `detectors`.
   * Set by `fit`.
   */
  declare nKnownDetectors: number;

  constructor(params: HNSAIDSAParams = {}) {
    super(withDefaults({ nClusters: 12 }, params));
  }

  override get usesLabels(): boolean {
    return true;
  }

  /** Balls around clusters of known non-self that tolerate self. */
  protected knownDetectors(space: SelfSpace, rng: RandomState): Spheres {
    let known = this.nonselfSamples;
    if (known.rows > 0) {
      known = known.filterRows(Array.from(space.clearance(known), (value) => value > 0));
    }
    if (known.rows === 0) {
      return { centers: Matrix.empty(space.nFeatures), radii: new Float64Array(0) };
    }
    const count = Math.min(
      this.params.nClusters,
      this.params.nDetectors,
      uniqueRows(known).rows.rows,
    );
    const model = kmeans(known, count, rng, { nInit: 5 });
    const centers: Float64Array[] = [];
    const radii: number[] = [];
    for (let label = 0; label < model.centers.rows; label++) {
      const members = known.filterRows(Array.from(model.labels, (value) => value === label));
      if (members.rows === 0) continue;
      let center = model.centers.row(label);
      let spread = 0;
      for (const gap of distancesTo(members, center)) spread = Math.max(spread, gap);
      let limit = space.clearance(Matrix.from([center]))[0]!;
      if (limit <= 0) {
        // The cluster straddles self; fall back to one of its members.
        const clearance = space.clearance(members);
        const best = argmax(clearance);
        center = members.row(best);
        limit = clearance[best]!;
      }
      centers.push(center);
      radii.push(Math.min(limit, Math.max(spread, space.selfRadius)));
    }
    return { centers: Matrix.from(centers, space.nFeatures), radii: Float64Array.from(radii) };
  }

  /** Detectors for attacks not seen before, by negative selection. */
  protected unknownDetectors(space: SelfSpace, rng: RandomState, limit: number): Spheres {
    const points = space.sample(rng, this.budget);
    const { centers, radii } = this.mature(space, points);
    return { centers: centers.sliceRows(0, limit), radii: radii.slice(0, Math.max(limit, 0)) };
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    this.trainSelfDetectors(space);
    const known = this.knownDetectors(space, rng);
    this.nKnownDetectors = known.centers.rows;
    const fresh = this.unknownDetectors(space, rng, this.params.nDetectors - known.centers.rows);
    return {
      centers: Matrix.vstack([known.centers, fresh.centers]),
      radii: concat(known.radii, fresh.radii),
    };
  }

  /** Cover the self samples with normal detectors of one radius. */
  protected trainSelfDetectors(space: SelfSpace): void {
    this.selfDetectorRadius = 1.5 * space.selfRadius;
    this.selfDetectors = space.samples.selectRows(
      greedyCover(space.samples, this.selfDetectorRadius),
    );
  }

  protected override score(Z: Matrix): Float64Array {
    const normal = sphereMargin(
      Z,
      this.selfDetectors,
      new Float64Array(this.selfDetectors.rows).fill(this.selfDetectorRadius),
    );
    const out = super.score(Z);
    for (let i = 0; i < out.length; i++) out[i]! -= normal[i]!;
    return out;
  }
}
