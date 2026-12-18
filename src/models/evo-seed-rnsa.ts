/** Fixed-radius NSA whose random seeds are evolved. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argsort } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import { RandomState } from "../core/random.js";
import { pairwiseMean } from "../ml/pairwise.js";
import { sphereMargin, type SelfSpace } from "../space.js";

/** Options of {@link EvoSeedRNSA}. */
export interface EvoSeedRNSAParams extends SphereParams {
  /**
   * Common detector radius; `null` as in `RNSA`.
   *
   * @defaultValue null
   */
  radius?: number | null;
  /**
   * Generations.
   *
   * @defaultValue 15
   */
  optimizationIter?: number;
  /**
   * Chromosomes per generation.
   *
   * @defaultValue 10
   */
  populationSize?: number;
  /**
   * Seeds per chromosome.
   *
   * @defaultValue 4
   */
  nGroups?: number;
}

/** Largest seed, exclusive. */
const TOP = 2 ** 31 - 1;

/**
 * Evolve the random seeds that generate the detector set.
 *
 * A chromosome is a list of seeds, and each seed deterministically expands
 * into one group of random detectors. A genetic algorithm searches for the
 * seeds whose detectors cover the most non-self space. Searching over a few
 * integers avoids evolving every detector coordinate.
 *
 * Reference: J. Zhang and W. Luo, "EvoSeedRNSAII: An improved evolutionary
 * algorithm for generating detectors in the real-valued negative selection
 * algorithms," Applied Soft Computing, 2014.
 */
export class EvoSeedRNSA extends BaseSphereNSA {
  declare readonly params: Required<EvoSeedRNSAParams>;

  /** Best chromosome: `nGroups` seeds. Set by `fit`. */
  declare seeds: Int32Array;
  /** Best coverage per generation. It never decreases. Set by `fit`. */
  declare fitnessHistory: number[];

  constructor(params: EvoSeedRNSAParams = {}) {
    super(
      withDefaults({ radius: null, optimizationIter: 15, populationSize: 10, nGroups: 4 }, params),
    );
  }

  /** Expand seeds into tolerant detector centers. */
  protected express(space: SelfSpace, seeds: ArrayLike<number>, radius: number): Matrix {
    const { nGroups, nDetectors } = this.params;
    const groups = Math.min(nGroups, nDetectors);
    const pool = Math.max(64, Math.floor(this.budget / groups));
    const parts: Matrix[] = [];
    for (let g = 0; g < groups; g++) {
      const size = Math.floor(nDetectors / groups) + (g < nDetectors % groups ? 1 : 0);
      const points = space.sample(new RandomState(seeds[g]!), pool);
      const tolerant = Array.from(space.clearance(points), (value) => value >= radius);
      parts.push(points.filterRows(tolerant).sliceRows(0, size));
    }
    return Matrix.vstack(parts, space.nFeatures);
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, optimizationIter, populationSize, nGroups } = this.params;
    const radius = space.packingRadius(rng, nDetectors, this.params.radius);
    const probes = space.nonselfProbes(rng, 1024);

    const fitness = (seeds: Int32Array): number => {
      const centers = this.express(space, seeds, radius);
      if (centers.rows === 0 || probes.rows === 0) return -Infinity;
      const margin = sphereMargin(probes, centers, new Float64Array(centers.rows).fill(radius));
      let covered = 0;
      for (let i = 0; i < margin.length; i++) if (margin[i]! >= 0) covered++;
      // The mean margin separates sets that cover no probe at all.
      return covered / margin.length + 1e-3 * pairwiseMean(margin);
    };

    const genes = Math.min(nGroups, nDetectors);
    let population: Int32Array[] = [];
    for (let i = 0; i < populationSize; i++) population.push(rng.randintArray(genes, 0, TOP));
    let scores = population.map(fitness);
    this.fitnessHistory = [Math.max(...scores)];
    for (let generation = 0; generation < optimizationIter; generation++) {
      const children: Int32Array[] = [];
      for (let c = 0; c < populationSize; c++) {
        // Two binary tournaments; the first drawn wins a tie.
        const pair: number[] = [];
        for (let t = 0; t < 2; t++) {
          const drawn = rng.randintArray(2, 0, population.length);
          pair.push(scores[drawn[1]!]! > scores[drawn[0]!]! ? drawn[1]! : drawn[0]!);
        }
        const mask = rng.uniformArray(genes);
        const child = Int32Array.from(mask, (value, g) =>
          value < 0.5 ? population[pair[0]!]![g]! : population[pair[1]!]![g]!,
        );
        const mutate = rng.uniformArray(genes);
        for (let g = 0; g < genes; g++) {
          if (mutate[g]! < 1 / genes) child[g] = rng.randint(TOP);
        }
        children.push(child);
      }
      const merged = [...population, ...children];
      const mergedScores = [...scores, ...children.map(fitness)];
      const best = argsort(mergedScores, true).slice(0, populationSize);
      population = Array.from(best, (i) => merged[i]!);
      scores = Array.from(best, (i) => mergedScores[i]!);
      this.fitnessHistory.push(scores[0]!);
    }
    this.seeds = population[0]!;
    const centers = this.express(space, this.seeds, radius);
    return { centers, radii: new Float64Array(centers.rows).fill(radius) };
  }
}
