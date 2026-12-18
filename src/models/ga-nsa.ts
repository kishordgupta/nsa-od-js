/** NSA optimised by a genetic algorithm. */

import { PopulationNSA, type PopulationParams } from "../base/population.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { coverageCredit } from "../optimize.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link GANSA}. */
export interface GANSAParams extends PopulationParams {
  /**
   * Chance of crossover, in [0, 1]; otherwise the detector is only mutated.
   *
   * @defaultValue 0.8
   */
  crossoverRate?: number;
  /**
   * Initial mutation size relative to the box. It decays to zero.
   *
   * @defaultValue 0.1
   */
  mutationScale?: number;
}

/**
 * Genetic-algorithm NSA.
 *
 * Detectors are real-coded chromosomes. Parents win binary tournaments on
 * the non-self space they cover, children come from blend crossover and
 * Gaussian mutation, and each child competes with the detector it replaces.
 *
 * Reference: X. Z. Gao, S. J. Ovaska and X. Wang, "Genetic
 * algorithms-based detector generation in negative selection algorithm,"
 * IEEE SMCals, 2006.
 */
export class GANSA extends PopulationNSA {
  declare readonly params: Required<GANSAParams>;

  constructor(params: GANSAParams = {}) {
    super(withDefaults({ crossoverRate: 0.8, mutationScale: 0.1 }, params));
  }

  protected propose(
    space: SelfSpace,
    rng: RandomState,
    population: Matrix,
    progress: number,
  ): Matrix {
    const { crossoverRate, mutationScale } = this.params;
    const n = population.rows;
    const d = population.cols;
    const probes = this.work.probes;
    const radii = space.clearance(population);
    let fitness = radii;
    if (probes.rows > 0) {
      const credit = coverageCredit(probes, population, radii);
      fitness = radii.map((radius, i) => (radius > 0 ? credit[i]! : -1));
    }
    // Two binary tournaments per child; the first drawn wins a tie.
    const pairs = rng.randintArray(2 * n * 2, 0, n);
    const winner = (parent: number, i: number): number => {
      const one = pairs[(parent * n + i) * 2]!;
      const two = pairs[(parent * n + i) * 2 + 1]!;
      return fitness[two]! > fitness[one]! ? two : one;
    };
    const blend = rng.uniformArray(n * d, -0.5, 1.5);
    const use = rng.uniformArray(n);
    const noise = rng.normalArray(n * d);
    const out = new Matrix(n, d);
    for (let i = 0; i < n; i++) {
      const first = population.row(winner(0, i));
      const second = population.row(winner(1, i));
      for (let k = 0; k < d; k++) {
        const at = i * d + k;
        const child =
          use[i]! < crossoverRate
            ? first[k]! + blend[at]! * (second[k]! - first[k]!)
            : population.data[at]!;
        const scale = mutationScale * (1 - progress) * (space.high[k]! - space.low[k]!);
        out.data[at] = child + noise[at]! * scale;
      }
    }
    return out;
  }
}
