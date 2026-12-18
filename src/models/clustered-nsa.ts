/** Clustered NSA with fruit fly optimisation. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { distance, uniqueRows } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { kmeans } from "../ml/kmeans.js";
import { compete } from "../optimize.js";
import { unitVectors, type SelfSpace } from "../space.js";

/** Options of {@link CNSA}. */
export interface CNSAParams extends SphereParams {
  /** Number of self clusters. @defaultValue 12 */
  nClusters?: number;
  /** Flight rounds. @defaultValue 15 */
  optimizationIter?: number;
  /** Flies per swarm. @defaultValue 6 */
  nFlies?: number;
}

/**
 * Clustered NSA whose detectors are placed by fruit fly optimisation.
 *
 * Self is clustered and the detector budget is shared between clusters by
 * size. Every detector is a swarm of flies that starts near its cluster and
 * flies in random directions. The whole swarm moves to the fly with the
 * best "smell", the non-self space it would cover that others do not.
 *
 * Reference: R. Chikh and S. Chikhi, "Clustered negative selection
 * algorithm and fruit fly optimization for email spam detection," Journal
 * of Ambient Intelligence and Humanized Computing, 2019.
 */
export class CNSA extends BaseSphereNSA {
  declare readonly params: Required<CNSAParams>;

  /** Centers of the self clusters. Set by `fit`. */
  declare clusterCenters: Matrix;

  constructor(params: CNSAParams = {}) {
    super(withDefaults({ nClusters: 12, optimizationIter: 15, nFlies: 6 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, optimizationIter, nFlies } = this.params;
    const d = space.nFeatures;
    const samples = space.samples;
    const nClusters = Math.min(this.params.nClusters, uniqueRows(samples).rows.rows);
    const model = kmeans(samples, nClusters, rng, { nInit: 5 });
    this.clusterCenters = model.centers;
    const share = new Float64Array(nClusters);
    for (const label of model.labels) share[label]! += 1;
    for (let c = 0; c < nClusters; c++) share[c]! /= samples.rows;
    const home = rng.choice(nClusters, nDetectors, true, share);
    let reach = space.selfRadius;
    for (let i = 0; i < samples.rows; i++) {
      reach = Math.max(reach, distance(samples.row(i), model.centers.row(model.labels[i]!)));
    }

    /**
     * One flight per detector: from `origin(i)`, in a random direction, over
     * `scale` times a random length in [low, high). Limited to the box.
     */
    const fly = (
      origin: (i: number) => ArrayLike<number>,
      scale: number,
      low: number,
      high: number,
    ): Matrix => {
      const length = rng.uniformArray(nDetectors, low, high);
      const directions = unitVectors(rng, nDetectors, d);
      for (let i = 0; i < nDetectors; i++) {
        const start = origin(i);
        const row = directions.row(i);
        for (let k = 0; k < d; k++) row[k] = start[k]! + scale * length[i]! * row[k]!;
      }
      return space.clip(directions);
    };

    let swarm = fly((i) => model.centers.row(home[i]!), reach, 0.5, 2);
    const probes = space.nonselfProbes(rng, 1024);
    for (let iteration = 0; iteration < optimizationIter; iteration++) {
      const step = reach * 0.9 ** iteration;
      const best = swarm.copy();
      let bestSmell: Float64Array | null = null;
      for (let trial = 0; trial < nFlies; trial++) {
        const candidate = fly((i) => swarm.row(i), step, 0, 1);
        const { parent, child } = compete(space, probes, swarm, candidate);
        bestSmell ??= parent;
        for (let i = 0; i < nDetectors; i++) {
          if (child[i]! > bestSmell[i]!) {
            best.setRow(i, candidate.row(i));
            bestSmell[i] = child[i]!;
          }
        }
      }
      swarm = best;
    }
    return this.mature(space, Matrix.vstack([swarm, space.sample(rng, this.budget)]));
  }
}
