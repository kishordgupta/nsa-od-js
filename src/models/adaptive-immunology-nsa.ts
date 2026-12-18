/** NSA driven by adaptive immunoregulation. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { selectUncovered, type SelfSpace } from "../space.js";
import { adaptiveRadii } from "./adaptive-nsa.js";

/** Options of {@link AINSA}. */
export interface AINSAParams extends SphereParams {
  /** Regulation rounds. @defaultValue 15 */
  optimizationIter?: number;
}

/**
 * Adaptive-immunoregulation NSA.
 *
 * The self radius of every self sample is computed from its neighbourhood.
 * Candidate positions are then regulated like antibodies: contact with self
 * stimulates movement away from it, and a high concentration of similar
 * detectors suppresses a candidate and pushes it towards open space.
 *
 * Reference: H. Deng and T. Yang, "A negative selection algorithm based on
 * adaptive immunoregulation," ICCIA, 2020.
 */
export class AINSA extends BaseSphereNSA {
  declare readonly params: Required<AINSAParams>;

  constructor(params: AINSAParams = {}) {
    super(withDefaults({ optimizationIter: 15 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, optimizationIter } = this.params;
    const d = space.nFeatures;
    const selfRadii = adaptiveRadii(space);
    let widest = -Infinity;
    for (const radius of selfRadii) widest = Math.max(widest, radius);
    const k = Math.min(8, space.samples.rows);

    const allowed = (points: Matrix): Float64Array => {
      const found = space.nearest(points, k);
      const out = new Float64Array(points.rows);
      for (let i = 0; i < points.rows; i++) {
        let radius = Infinity;
        for (let s = 0; s < k; s++) {
          const gap = found.distances.data[i * k + s]! - selfRadii[found.indices[i * k + s]!]!;
          if (gap < radius) radius = gap;
        }
        // Bound for selves beyond the k nearest, which were not checked.
        if (k !== space.samples.rows) {
          radius = Math.min(radius, found.distances.data[i * k + k - 1]! - widest);
        }
        out[i] = radius;
      }
      return out;
    };

    let points = space.sample(rng, 2 * nDetectors);
    const n = points.rows;
    const reach = new Float64Array(n);
    const push = new Float64Array(d);
    for (let iteration = 0; iteration < optimizationIter; iteration++) {
      const size = allowed(points);
      const decay = 1.0 - iteration / optimizationIter;
      for (let j = 0; j < n; j++) reach[j] = Math.max(size[j]!, space.selfRadius);
      const stimulation = space.awayFromSelf(points, 3);
      const moved = new Matrix(n, d);
      for (let i = 0; i < n; i++) {
        const point = points.row(i);
        const move = moved.row(i);
        if (size[i]! > 0) {
          // Suppression by the concentration of similar detectors.
          let concentration = 0;
          push.fill(0);
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const other = points.row(j);
            let total = 0;
            for (let c = 0; c < d; c++) total += (point[c]! - other[c]!) ** 2;
            const affinity = Math.exp(-((Math.sqrt(total) / reach[j]!) ** 2));
            concentration += affinity;
            for (let c = 0; c < d; c++) push[c]! += affinity * (point[c]! - other[c]!);
          }
          let norm = 0;
          for (let c = 0; c < d; c++) norm += push[c]! * push[c]!;
          norm = Math.sqrt(norm);
          const divisor = norm > 1e-12 ? norm : 1.0;
          const weight = concentration / (1 + concentration);
          for (let c = 0; c < d; c++) move[c] = weight * (push[c]! / divisor);
        } else {
          // Contact with self stimulates movement away from it.
          move.set(stimulation.row(i));
        }
        for (let c = 0; c < d; c++) move[c] = point[c]! + decay * reach[i]! * 0.5 * move[c]!;
      }
      const clipped = space.clip(moved);
      const movedSize = allowed(clipped);
      for (let i = 0; i < n; i++) {
        if (movedSize[i]! > 0 || size[i]! <= 0) points.setRow(i, clipped.row(i));
      }
    }
    // Random candidates top up the regulated ones near the boundary.
    points = Matrix.vstack([points, space.sample(rng, this.budget)]);
    const size = allowed(points);
    const keep = selectUncovered(points, size, nDetectors);
    return { centers: points.selectRows(keep), radii: Float64Array.from(keep, (i) => size[i]!) };
  }
}
