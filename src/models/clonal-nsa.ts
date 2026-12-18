/** NSA optimised by clonal selection. */

import { PopulationNSA, type PopulationParams } from "../base/population.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { argsortQuick } from "../ml/quicksort.js";
import { compete } from "../optimize.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link ClonalNSA}. */
export interface ClonalNSAParams extends PopulationParams {
  /**
   * Clones per detector and round.
   *
   * @defaultValue 5
   */
  nClones?: number;
  /**
   * Share of detectors challenged by random newcomers each round, in
   * [0, 1).
   *
   * @defaultValue 0.1
   */
  replaceFraction?: number;
}

/**
 * Clonal-optimisation NSA.
 *
 * Detectors are ranked by affinity, the non-self space they cover alone.
 * Good detectors are cloned with small mutations and poor ones with large
 * mutations. The best clone competes with its parent, and the worst
 * detectors are replaced by new random ones (receptor editing).
 *
 * Reference: X. Z. Gao, S. J. Ovaska, X. Wang and M.-Y. Chow, "Clonal
 * optimization of negative selection algorithm with applications in motor
 * fault detection," IEEE SMC, 2006.
 */
export class ClonalNSA extends PopulationNSA {
  declare readonly params: Required<ClonalNSAParams>;

  constructor(params: ClonalNSAParams = {}) {
    super(withDefaults({ nClones: 5, replaceFraction: 0.1 }, params));
  }

  protected propose(
    space: SelfSpace,
    rng: RandomState,
    population: Matrix,
    _progress: number,
  ): Matrix {
    const { nClones, replaceFraction } = this.params;
    const n = population.rows;
    const d = population.cols;
    const probes = this.work.probes;
    const affinity = compete(space, probes, population, population).parent;
    // Rank 0 is the best detector and rank 1 the worst. Detectors that sit
    // on the same corner of the box tie; NumPy's order decides their ranks.
    const order = argsortQuick(affinity.map((value) => -value));
    const rank = new Float64Array(n);
    if (n > 1) {
      const step = 1 / (n - 1);
      for (let i = 0; i < n; i++) rank[order[i]!] = i * step;
      rank[order[n - 1]!] = 1;
    }
    const best = population.copy();
    const bestFit = new Float64Array(n).fill(-Infinity);
    for (let round = 0; round < nClones; round++) {
      const clone = rng.normalMatrix(n, d);
      for (let i = 0; i < n; i++) {
        const size = 0.02 + 0.2 * rank[i]!;
        for (let k = 0; k < d; k++) {
          const at = i * d + k;
          const scale = size * (space.high[k]! - space.low[k]!);
          clone.data[at] = population.data[at]! + scale * clone.data[at]!;
        }
      }
      const clipped = space.clip(clone);
      const fit = compete(space, probes, population, clipped).child;
      for (let i = 0; i < n; i++) {
        if (fit[i]! > bestFit[i]!) {
          best.setRow(i, clipped.row(i));
          bestFit[i] = fit[i]!;
        }
      }
    }
    const worst: number[] = [];
    for (let i = 0; i < n; i++) if (rank[i]! > 1 - replaceFraction) worst.push(i);
    const fresh = space.sample(rng, worst.length);
    worst.forEach((row, i) => best.setRow(row, fresh.row(i)));
    return best;
  }
}
