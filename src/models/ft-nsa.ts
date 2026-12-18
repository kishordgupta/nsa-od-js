/** NSA with further training (self detectors). */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import type { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { greedyCover, sphereMargin, type SelfSpace } from "../space.js";

/** Options of {@link FtNSA}. */
export interface FtNSAParams extends SphereParams {
  /**
   * Radius of the self detectors as a multiple of the self radius.
   *
   * @defaultValue 1.5
   */
  selfDetectorScale?: number;
}

/**
 * NSA with a further training stage that covers the self region.
 *
 * Initial training covers non-self space with variable-radius detectors.
 * Further training replaces the self samples with a smaller set of self
 * detectors. A sample is assigned to whichever kind of detector matches it
 * more strongly, so holes between detectors no longer default to normal and
 * the self samples are not needed at test time.
 *
 * Reference: M. Gong, J. Zhang, J. Ma and L. Jiao, "An efficient negative
 * selection algorithm with further training for anomaly detection,"
 * Knowledge-Based Systems, 2012.
 */
export class FtNSA extends BaseSphereNSA {
  declare readonly params: Required<FtNSAParams>;

  /** Centers of the self detectors. Set by `fit`. */
  declare selfDetectors: Matrix;
  /** Their common radius. Set by `fit`. */
  declare selfDetectorRadius: number;

  constructor(params: FtNSAParams = {}) {
    super(withDefaults({ selfDetectorScale: 1.5 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const radius = this.params.selfDetectorScale * space.selfRadius;
    this.selfDetectors = space.samples.selectRows(greedyCover(space.samples, radius));
    this.selfDetectorRadius = radius;
    return this.mature(space, space.sample(rng, this.budget));
  }

  protected override score(Z: Matrix): Float64Array {
    const selfMatch = sphereMargin(
      Z,
      this.selfDetectors,
      new Float64Array(this.selfDetectors.rows).fill(this.selfDetectorRadius),
    );
    const out = super.score(Z);
    for (let i = 0; i < out.length; i++) out[i]! -= selfMatch[i]!;
    return out;
  }
}
