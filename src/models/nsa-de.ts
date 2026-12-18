/** NSA optimised by differential evolution. */

import { PopulationNSA, type PopulationParams } from "../base/population.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { quantile } from "../core/stats.js";
import { fitLof, lofScoreSamples, type LofModel } from "../ml/lof.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link NSADE}. */
export interface NSADEParams extends PopulationParams {
  /**
   * Scale of the difference vectors.
   *
   * @defaultValue 0.5
   */
  differentialWeight?: number;
  /**
   * Chance of taking each coordinate from the mutant, in [0, 1].
   *
   * @defaultValue 0.7
   */
  crossoverRate?: number;
}

/**
 * Differential-evolution NSA with a local outlier factor objective.
 *
 * Detector positions evolve by DE/rand/1/bin. Their fitness combines the
 * local outlier factor with respect to self, which pushes detectors away
 * from normal data, with the non-self space they cover alone.
 *
 * Reference: I. Idris, A. Selamat and S. Omatu, "Hybrid email spam
 * detection model with negative selection algorithm and differential
 * evolution," Engineering Applications of Artificial Intelligence, 2014.
 */
export class NSADE extends PopulationNSA {
  declare readonly params: Required<NSADEParams>;

  constructor(params: NSADEParams = {}) {
    super(withDefaults({ differentialWeight: 0.5, crossoverRate: 0.7 }, params));
  }

  protected override start(space: SelfSpace, rng: RandomState): void {
    const samples = space.samples;
    const n = samples.rows;
    this.work.lof = null;
    if (n > 2) {
      // Jitter keeps duplicate rows from giving infinite densities.
      const jittered = rng.normalMatrix(n, samples.cols, 0, 1e-6);
      for (let i = 0; i < jittered.data.length; i++) jittered.data[i]! += samples.data[i]!;
      this.work.lof = fitLof(jittered, Math.min(20, n - 1));
      const probes = this.work.probes;
      this.work.cap = probes.rows > 0 ? quantile(this.factor(probes), 0.5) : 1.0;
    }
  }

  /** Local outlier factor of each point with respect to self. */
  protected factor(points: Matrix): Float64Array {
    const scores = lofScoreSamples(this.work.lof as LofModel, points);
    for (let i = 0; i < scores.length; i++) scores[i] = -scores[i]!;
    return scores;
  }

  protected propose(
    _space: SelfSpace,
    rng: RandomState,
    population: Matrix,
    _progress: number,
  ): Matrix {
    const { differentialWeight, crossoverRate } = this.params;
    const n = population.rows;
    const d = population.cols;
    const a = rng.randintArray(n, 0, n);
    const b = rng.randintArray(n, 0, n);
    const c = rng.randintArray(n, 0, n);
    const cross = rng.uniformArray(n * d);
    const forced = rng.randintArray(n, 0, d);
    const out = new Matrix(n, d);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < d; k++) {
        const take = cross[i * d + k]! < crossoverRate || k === forced[i];
        out.data[i * d + k] = take
          ? population.get(a[i]!, k) +
            differentialWeight * (population.get(b[i]!, k) - population.get(c[i]!, k))
          : population.data[i * d + k]!;
      }
    }
    return out;
  }

  protected override fitness(
    space: SelfSpace,
    parents: Matrix,
    children: Matrix,
  ): { parent: Float64Array; child: Float64Array } {
    const { parent, child } = super.fitness(space, parents, children);
    if (this.work.lof === null) return { parent, child };
    const cap = this.work.cap as number;
    const scale = 0.1 / cap / parents.rows;
    // Capped: beyond the typical factor, distance alone gains nothing.
    const add = (value: Float64Array, factor: Float64Array): Float64Array =>
      value.map((item, i) => item + scale * Math.min(factor[i]!, cap));
    return { parent: add(parent, this.factor(parents)), child: add(child, this.factor(children)) };
  }
}
