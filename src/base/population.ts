/** Shared loop for detectors found by population-based optimisation. */

import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { compete } from "../optimize.js";
import type { SelfSpace } from "../space.js";
import { BaseSphereNSA, type SphereParams, type Spheres } from "./nsa.js";

/** Options of detectors that optimise a population of positions. */
export interface PopulationParams extends SphereParams {
  /**
   * Optimisation rounds.
   *
   * @defaultValue 15
   */
  optimizationIter?: number;
}

/**
 * Template: optimise detector positions, then mature them.
 *
 * Subclasses implement {@link PopulationNSA.propose}, which returns one new
 * position per detector. A proposal replaces its parent only if it covers
 * more non-self space that the rest of the population leaves open.
 */
export abstract class PopulationNSA extends BaseSphereNSA {
  declare readonly params: Required<PopulationParams>;

  /**
   * Optimiser state, which exists only while detectors are generated.
   * `probes` are the non-self points used as the objective; subclasses add
   * their own entries in {@link PopulationNSA.start}.
   */
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  declare protected work: { probes: Matrix; [key: string]: any };

  constructor(params: PopulationParams = {}) {
    super(withDefaults({ optimizationIter: 15 }, params));
  }

  /** Store optimiser state on `this.work`; called once per fit. */
  protected start(_space: SelfSpace, _rng: RandomState): void {}

  /**
   * Return one new position per detector.
   *
   * @param progress Share of the rounds done so far, in [0, 1).
   */
  protected abstract propose(
    space: SelfSpace,
    rng: RandomState,
    population: Matrix,
    progress: number,
  ): Matrix;

  /** Fitness of every parent and of the child that would replace it. */
  protected fitness(
    space: SelfSpace,
    parents: Matrix,
    children: Matrix,
  ): { parent: Float64Array; child: Float64Array } {
    return compete(space, this.work.probes, parents, children);
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const population = space.sample(rng, this.params.nDetectors);
    this.work = { probes: space.nonselfProbes(rng, 1024) };
    this.start(space, rng);
    try {
      for (let iteration = 0; iteration < this.params.optimizationIter; iteration++) {
        const progress = iteration / this.params.optimizationIter;
        const children = space.clip(this.propose(space, rng, population, progress));
        const { parent, child } = this.fitness(space, population, children);
        for (let j = 0; j < population.rows; j++) {
          if (child[j]! > parent[j]!) population.setRow(j, children.row(j));
        }
      }
    } finally {
      delete (this as Record<string, unknown>).work;
    }
    // Optimised detectors come first. Random candidates then fill the gaps
    // along the self boundary that large detectors cannot reach.
    const points = Matrix.vstack([population, space.sample(rng, this.budget)]);
    return this.mature(space, points);
  }
}
