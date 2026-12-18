/** Randomised real-valued negative selection (Monte Carlo + annealing). */

import type { Spheres } from "../base/nsa.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { anneal } from "../optimize.js";
import type { SelfSpace } from "../space.js";
import { RNSA, type RNSAParams } from "./rnsa.js";

/**
 * Options of {@link RRNSA}. `maxIter` and `maxAge` of {@link RNSA} are not
 * used: the detectors are spread by annealing instead of by migration.
 */
export interface RRNSAParams extends RNSAParams {
  /**
   * Upper limit on the estimated number of detectors.
   *
   * @defaultValue 128
   */
  nDetectors?: number;
  /**
   * Common detector radius; see {@link RNSA}.
   *
   * @defaultValue null
   */
  radius?: number | null;
  /**
   * Annealing sweeps.
   *
   * @defaultValue 15
   */
  optimizationIter?: number;
}

/**
 * Randomised RNSA: estimate how many detectors are needed, then spread.
 *
 * Monte Carlo sampling estimates the volume of non-self space, which gives
 * the number of fixed-radius detectors needed to cover it. Simulated
 * annealing then spreads them to minimise overlap.
 *
 * Reference: F. Gonzalez, D. Dasgupta and L. F. Nino, "A randomized
 * real-valued negative selection algorithm," ICARIS, 2003.
 */
export class RRNSA extends RNSA {
  declare readonly params: Required<RRNSAParams>;

  /** Monte Carlo estimate of the non-self share of the box. Set by `fit`. */
  declare nonselfFraction: number;
  /**
   * Overlap energy before and after annealing. Set by `fit` when there is
   * more than one detector.
   */
  declare energy: [number, number];

  constructor(params: RRNSAParams = {}) {
    super(withDefaults({ optimizationIter: 15 }, params));
  }

  protected override generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, optimizationIter } = this.params;
    const d = space.nFeatures;
    const radius = space.packingRadius(rng, nDetectors, this.params.radius);
    const clearance = space.clearance(space.sample(rng, 2048));
    let open = 0;
    for (let i = 0; i < clearance.length; i++) if (clearance[i]! > 0) open++;
    this.nonselfFraction = open / clearance.length;
    // A sphere of this radius circumscribes a cube of side 2r/sqrt(d).
    let logCount = 0;
    for (let j = 0; j < d; j++)
      logCount += Math.log(Math.max(space.high[j]! - space.low[j]!, 1e-12));
    logCount =
      logCount +
      Math.log(Math.max(this.nonselfFraction, 1e-12)) -
      d * Math.log((2 * radius) / Math.sqrt(d));
    let target = nDetectors;
    if (logCount < Math.log(nDetectors)) {
      target = Math.max(1, Math.trunc(Math.ceil(Math.exp(logCount))));
    }
    const filled = this.fill(space, rng, Matrix.empty(d), radius);
    let centers = filled.centers.sliceRows(0, target);
    if (centers.rows > 1) {
      const result = anneal(space, rng, centers, radius, optimizationIter);
      centers = result.centers;
      this.energy = [result.initialEnergy, result.bestEnergy];
    }
    return { centers, radii: filled.radii.slice(0, target) };
  }
}
