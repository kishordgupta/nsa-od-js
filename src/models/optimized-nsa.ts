/** Real-valued NSA optimised by re-heating simulated annealing. */

import type { Spheres } from "../base/nsa.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { anneal } from "../optimize.js";
import type { SelfSpace } from "../space.js";
import { RNSA, type RNSAParams } from "./rnsa.js";

/**
 * Options of {@link OptimizedNSA}. `maxIter` and `maxAge` of {@link RNSA}
 * are not used: the detectors are spread by annealing instead of by
 * migration.
 */
export interface OptimizedNSAParams extends RNSAParams {
  /**
   * Annealing sweeps per temperature cycle.
   *
   * @defaultValue 15
   */
  optimizationIter?: number;
  /**
   * Times the temperature is raised again.
   *
   * @defaultValue 2
   */
  nReheats?: number;
}

/**
 * Redistribute a fixed number of detectors with re-heating annealing.
 *
 * Random tolerant detectors are moved to reduce their overlap while their
 * number stays constant. The temperature is raised again several times to
 * escape local optima. Finally each radius grows to the largest tolerant
 * value.
 *
 * Reference: A. Xu et al., "Optimization and application of real-valued
 * negative selection algorithm," Procedia Engineering, 2011.
 */
export class OptimizedNSA extends RNSA {
  declare readonly params: Required<OptimizedNSAParams>;

  /**
   * Overlap energy before and after optimisation. Set by `fit` when there
   * is more than one detector.
   */
  declare energy: [number, number];

  constructor(params: OptimizedNSAParams = {}) {
    super(withDefaults({ optimizationIter: 15, nReheats: 2 }, params));
  }

  protected override generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, optimizationIter, nReheats } = this.params;
    const radius = space.packingRadius(rng, nDetectors, this.params.radius);
    const filled = this.fill(space, rng, Matrix.empty(space.nFeatures), radius);
    let centers = filled.centers;
    if (centers.rows > 1) {
      const result = anneal(space, rng, centers, radius, optimizationIter, nReheats);
      centers = result.centers;
      this.energy = [result.initialEnergy, result.bestEnergy];
    }
    const clearance = space.clearance(centers);
    return { centers, radii: filled.radii.map((value, i) => Math.max(value, clearance[i]!)) };
  }
}
