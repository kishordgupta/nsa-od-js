/** NSA optimised by particle swarms. */

import { PopulationNSA, type PopulationParams } from "../base/population.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link NSAPSO}. */
export interface NSAPSOParams extends PopulationParams {
  /**
   * Share of the velocity kept between rounds.
   *
   * @defaultValue 0.7
   */
  inertia?: number;
  /**
   * Pull towards the personal best.
   *
   * @defaultValue 1.4
   */
  cognitive?: number;
  /**
   * Pull towards the neighbourhood best.
   *
   * @defaultValue 1.4
   */
  social?: number;
}

/**
 * Particle-swarm NSA.
 *
 * Every detector is a particle with a velocity, a personal best position
 * and the best position among its ring neighbours. The ring topology keeps
 * the swarm from collapsing onto a single global best, since a detector set
 * needs many good positions.
 *
 * Reference: I. Idris and A. Selamat, "Improved email spam detection model
 * with negative selection algorithm and particle swarm optimization,"
 * Applied Soft Computing, 2014.
 */
export class NSAPSO extends PopulationNSA {
  declare readonly params: Required<NSAPSOParams>;

  constructor(params: NSAPSOParams = {}) {
    super(withDefaults({ inertia: 0.7, cognitive: 1.4, social: 1.4 }, params));
  }

  protected override start(space: SelfSpace, rng: RandomState): void {
    const n = this.params.nDetectors;
    const d = space.nFeatures;
    const span = space.high.map((value, j) => value - space.low[j]!);
    const velocity = new Matrix(n, d, rng.uniformArray(n * d, -1, 1));
    for (let i = 0; i < velocity.data.length; i++)
      velocity.data[i] = 0.1 * span[i % d]! * velocity.data[i]!;
    this.work.position = null;
    this.work.velocity = velocity;
    this.work.limit = span.map((value) => 0.2 * value);
  }

  protected propose(space: SelfSpace, rng: RandomState, best: Matrix, _progress: number): Matrix {
    // `best` holds personal bests: the template only accepts gains.
    const { inertia, cognitive, social } = this.params;
    if (this.work.position === null) this.work.position = best.copy();
    const position = this.work.position as Matrix;
    const velocity = this.work.velocity as Matrix;
    const limit = this.work.limit as Float64Array;
    const n = best.rows;
    const d = best.cols;
    const gain = space.clearance(best).map((value) => Math.max(value, 0));
    // The leader is the best of the previous, own and next particle.
    const leader = new Int32Array(n);
    for (let j = 0; j < n; j++) {
      let top = (j + n - 1) % n;
      if (gain[j]! > gain[top]!) top = j;
      if (gain[(j + 1) % n]! > gain[top]!) top = (j + 1) % n;
      leader[j] = top;
    }
    const r1 = rng.uniformArray(n * d);
    const r2 = rng.uniformArray(n * d);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < d; k++) {
        const at = i * d + k;
        const here = position.data[at]!;
        const pull =
          inertia * velocity.data[at]! +
          cognitive * r1[at]! * (best.data[at]! - here) +
          social * r2[at]! * (best.data[leader[i]! * d + k]! - here);
        velocity.data[at] = Math.min(Math.max(pull, -limit[k]!), limit[k]!);
        position.data[at] = here + velocity.data[at]!;
      }
    }
    this.work.position = space.clip(position);
    return (this.work.position as Matrix).copy();
  }
}
