/** Boundary-aware V-detector. */

import { norm, rowNorms } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { Spheres } from "../base/nsa.js";
import type { SelfSpace } from "../space.js";
import { VDetector, type VDetectorParams } from "./v-detector.js";

/** Options of {@link BoundaryVDetector}. */
export interface BoundaryVDetectorParams extends VDetectorParams {
  /**
   * A sample is on the edge when the mean unit vector to its neighbours is
   * at least this long (0 is fully surrounded, 1 is fully one-sided).
   *
   * @defaultValue 0.5
   */
  edgeThreshold?: number;
}

/**
 * V-detector that treats the self samples collectively, not one by one.
 *
 * A self ball that protrudes from the self region takes space that belongs
 * to non-self. Self samples on the edge of the self region therefore get no
 * protective radius on their outward side, which lets detectors reach the
 * boundary. Interior samples keep the full radius.
 *
 * Reference: Z. Ji et al., "A boundary-aware negative selection algorithm,"
 * 9th International Conference on Artificial Intelligence and Soft
 * Computing, ACTA Press, 2005.
 */
export class BoundaryVDetector extends VDetector {
  declare readonly params: Required<BoundaryVDetectorParams>;

  /**
   * Mask of self samples treated as boundary samples: 1 for a boundary
   * sample, 0 otherwise. Set by `fit`.
   */
  declare boundarySelf: Uint8Array;
  /**
   * Inward direction of every self sample. It exists only while detectors
   * are generated.
   */
  declare protected inward: Matrix;

  constructor(params: BoundaryVDetectorParams = {}) {
    super(withDefaults({ edgeThreshold: 0.5 }, params));
  }

  protected override generate(space: SelfSpace, rng: RandomState): Spheres {
    const { edgeThreshold } = this.params;
    const inward = edgeVectors(space);
    this.boundarySelf = Uint8Array.from(rowNorms(inward), (size) =>
      size >= edgeThreshold ? 1 : 0,
    );
    this.inward = inward;
    try {
      return super.generate(space, rng);
    } finally {
      delete (this as Record<string, unknown>).inward;
    }
  }

  protected override radii(space: SelfSpace, centers: Matrix): Float64Array {
    const samples = space.samples;
    const inward = this.inward;
    const d = centers.cols;
    const found = space.nearest(centers, Math.min(8, samples.rows));
    const k = found.k;
    // Selves beyond the k nearest are at least as far as the k-th one.
    const reserve = k === samples.rows ? 0 : space.selfRadius;
    const out = new Float64Array(centers.rows);
    for (let i = 0; i < centers.rows; i++) {
      let allowed = Infinity;
      for (let s = 0; s < k; s++) {
        const index = found.indices[i * k + s]!;
        const gap = found.distances.data[i * k + s]!;
        let relaxed = false;
        if (this.boundarySelf[index]) {
          let outward = 0;
          for (let c = 0; c < d; c++) {
            outward +=
              (centers.data[i * d + c]! - samples.data[index * d + c]!) *
              inward.data[index * d + c]!;
          }
          relaxed = outward < 0;
        }
        const limit = gap - (relaxed ? 0 : space.selfRadius);
        if (limit < allowed) allowed = limit;
      }
      const beyond = found.distances.data[i * k + k - 1]! - reserve;
      out[i] = Math.min(allowed, beyond);
    }
    return out;
  }
}

/**
 * Mean unit vector from each self sample to its `k` neighbours.
 *
 * It is short for surrounded samples and points inward for edge samples.
 */
export function edgeVectors(space: SelfSpace, k = 8): Matrix {
  const samples = space.samples;
  const n = samples.rows;
  const d = samples.cols;
  const out = new Matrix(n, d);
  k = Math.min(k, n - 1);
  if (k < 1) return out;
  // The first neighbour of a sample is the sample itself.
  const found = space.nearest(samples, k + 1);
  const offset = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    const row = out.row(i);
    for (let s = 1; s <= k; s++) {
      const neighbor = found.indices[i * (k + 1) + s]!;
      for (let c = 0; c < d; c++) {
        offset[c] = samples.data[neighbor * d + c]! - samples.data[i * d + c]!;
      }
      const size = norm(offset);
      const divisor = size > 1e-12 ? size : 1;
      for (let c = 0; c < d; c++) row[c]! += offset[c]! / divisor;
    }
    for (let c = 0; c < d; c++) row[c]! /= k;
  }
  return out;
}
