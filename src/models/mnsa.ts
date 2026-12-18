/** Multiple negative selection with co-stimulation. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { concat } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { SelfSpace, sphereMargin } from "../space.js";

/** Options of {@link MNSA}. */
export interface MNSAParams extends SphereParams {
  /** Number of populations. @defaultValue 5 */
  nEstimators?: number;
  /**
   * Share of populations that must agree, in (0, 1].
   *
   * @defaultValue 0.5
   */
  costimulation?: number;
  /**
   * Share of self samples given to each population, in (0, 1].
   *
   * @defaultValue 0.7
   */
  subsample?: number;
}

/**
 * Multiple NSA: an alarm needs a second signal.
 *
 * Several detector populations are matured independently on random parts of
 * the self set. As in immune co-stimulation, a match by one population is
 * not enough: the score is the margin that at least a `costimulation` share
 * of the populations agrees on, which lowers false alarms.
 *
 * Reference: M. E. Pamukov and V. K. Poulkov, "Multiple negative selection
 * algorithm: Improving detection error rates in IoT intrusion detection
 * systems," IDAACS, 2017.
 */
export class MNSA extends BaseSphereNSA {
  declare readonly params: Required<MNSAParams>;

  /** Detectors of every population. Set by `fit`. */
  declare populations: Spheres[];

  constructor(params: MNSAParams = {}) {
    super(withDefaults({ nEstimators: 5, costimulation: 0.5, subsample: 0.7 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const n = space.samples.rows;
    const size = Math.max(1, Math.ceil(this.params.subsample * n));
    this.populations = [];
    for (let estimator = 0; estimator < this.params.nEstimators; estimator++) {
      const part = new SelfSpace(
        space.samples.selectRows(rng.choice(n, size, false)),
        space.selfRadius,
      );
      this.populations.push(this.mature(part, space.sample(rng, this.budget)));
    }
    return {
      centers: Matrix.vstack(
        this.populations.map((population) => population.centers),
        space.nFeatures,
      ),
      radii: concat(...this.populations.map((population) => population.radii)),
    };
  }

  protected override score(Z: Matrix): Float64Array {
    const margins = this.populations.map((population) =>
      sphereMargin(Z, population.centers, population.radii),
    );
    const votes = Math.ceil(this.params.costimulation * margins.length);
    const out = new Float64Array(Z.rows);
    const column = new Float64Array(margins.length);
    for (let i = 0; i < Z.rows; i++) {
      for (let p = 0; p < margins.length; p++) column[p] = margins[p]![i]!;
      // Ascending order, so the `votes`-th largest margin is counted from the end.
      column.sort();
      out[i] = column[margins.length - votes]!;
    }
    return out;
  }
}
