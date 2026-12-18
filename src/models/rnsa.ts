/** Real-valued negative selection with fixed-radius, migrating detectors. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link RNSA}. */
export interface RNSAParams extends SphereParams {
  /**
   * Common detector radius in scaled space. `null` picks the radius at
   * which `nDetectors` spheres tile the box, capped so that tolerant
   * positions exist.
   *
   * @defaultValue null
   */
  radius?: number | null;
  /** Number of movement rounds. @defaultValue 30 */
  maxIter?: number;
  /**
   * Consecutive rounds a detector may touch self before replacement.
   *
   * @defaultValue 5
   */
  maxAge?: number;
}

/**
 * Real-valued NSA with equal-radius detectors that move and age.
 *
 * Detectors start at random positions. One that touches self moves away
 * from its nearest self samples and ages; when too old it is replaced. One
 * that tolerates self moves away from overlapping detectors. Step sizes
 * decay so the population settles.
 *
 * Reference: F. Gonzalez and D. Dasgupta, "Anomaly detection using
 * real-valued negative selection," Genetic Programming and Evolvable
 * Machines, 2003.
 */
export class RNSA extends BaseSphereNSA {
  declare readonly params: Required<RNSAParams>;

  constructor(params: RNSAParams = {}) {
    super(withDefaults({ radius: null, maxIter: 30, maxAge: 5 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, maxIter, maxAge } = this.params;
    const radius = space.packingRadius(rng, nDetectors, this.params.radius);
    let centers = space.sample(rng, nDetectors);
    const n = centers.rows;
    const d = centers.cols;
    const age = new Int32Array(n);
    for (let iteration = 0; iteration < maxIter; iteration++) {
      const step = radius * Math.exp(-iteration / maxIter);
      const clearance = space.clearance(centers);
      const touching = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        touching[i] = clearance[i]! < radius ? 1 : 0;
        age[i] = touching[i] ? age[i]! + 1 : 0;
      }
      const move = new Matrix(n, d);
      const touched: number[] = [];
      for (let i = 0; i < n; i++) if (touching[i]) touched.push(i);
      if (touched.length > 0) {
        const away = space.awayFromSelf(centers.selectRows(touched), 3);
        touched.forEach((row, i) => move.setRow(row, away.row(i)));
      }
      // Tolerant detectors are pushed away from the detectors they overlap.
      const push = new Float64Array(d);
      for (let i = 0; i < n; i++) {
        if (touching[i]) continue;
        push.fill(0);
        let nearest = Infinity;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          let total = 0;
          for (let k = 0; k < d; k++) total += (centers.get(i, k) - centers.get(j, k)) ** 2;
          const gap = Math.sqrt(total);
          if (gap < nearest) nearest = gap;
          const weight = Math.exp(-((gap / (2 * radius)) ** 2));
          for (let k = 0; k < d; k++) push[k]! += weight * (centers.get(i, k) - centers.get(j, k));
        }
        if (!(nearest < 2 * radius)) continue;
        let size = 0;
        for (let k = 0; k < d; k++) size += push[k]! * push[k]!;
        size = Math.sqrt(size);
        const divisor = size > 1e-12 ? size : 1;
        for (let k = 0; k < d; k++) move.set(i, k, push[k]! / divisor);
      }
      for (let i = 0; i < move.data.length; i++) {
        move.data[i] = centers.data[i]! + step * move.data[i]!;
      }
      centers = space.clip(move);
      const old: number[] = [];
      for (let i = 0; i < n; i++) if (age[i]! > maxAge) old.push(i);
      const fresh = space.sample(rng, old.length);
      old.forEach((row, i) => {
        centers.setRow(row, fresh.row(i));
        age[row] = 0;
      });
    }
    return this.fill(space, rng, centers, radius);
  }

  /** Drop non-tolerant detectors and refill from random candidates. */
  protected fill(space: SelfSpace, rng: RandomState, centers: Matrix, radius: number): Spheres {
    const { nDetectors } = this.params;
    const tolerant = (points: Matrix): Matrix =>
      points.filterRows(Array.from(space.clearance(points), (value) => value >= radius));
    centers = tolerant(centers);
    let spent = 0;
    while (centers.rows < nDetectors && spent < this.budget) {
      const fresh = space.sample(rng, Math.min(512, this.budget - spent));
      spent += fresh.rows;
      centers = Matrix.vstack([centers, tolerant(fresh)]).sliceRows(0, nDetectors);
    }
    return { centers, radii: new Float64Array(centers.rows).fill(radius) };
  }
}
