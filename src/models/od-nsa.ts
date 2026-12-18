/** NSA with optimised detector radii. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argmax, cdist, concat } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link ODNSA}. */
export interface ODNSAParams extends SphereParams {
  /**
   * Maximum passes over the detectors; stops early once stable.
   *
   * @defaultValue 15
   */
  optimizationIter?: number;
  /**
   * Cost of covering a probe twice, relative to the gain of covering it
   * once.
   *
   * @defaultValue 0.2
   */
  overlapCost?: number;
}

/**
 * Optimised-detector NSA.
 *
 * The radius of every detector is tuned to cover as much non-self space as
 * possible at the lowest overlap. Detectors that cover nothing of their own
 * are then dropped and their slots reused for uncovered space.
 *
 * Reference: F. Selahshoor, H. Jazayeriy and H. Omranpour, "Intrusion
 * detection systems using real-valued negative selection algorithm with
 * optimized detectors," ICSPIS, 2019.
 */
export class ODNSA extends BaseSphereNSA {
  declare readonly params: Required<ODNSAParams>;

  /** Objective after each pass; it never increases. Set by `fit`. */
  declare costHistory: number[];

  constructor(params: ODNSAParams = {}) {
    super(withDefaults({ optimizationIter: 15, overlapCost: 0.2 }, params));
  }

  /** Shares of its largest radius that a detector may take. */
  protected get scales(): readonly number[] {
    return [1.0, 0.9, 0.8, 0.7, 0.6, 0.5];
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { optimizationIter, overlapCost } = this.params;
    const scales = this.scales;
    const start = this.mature(space, space.sample(rng, this.budget));
    const centers = start.centers;
    const largest = start.radii;
    const probes = space.nonselfProbes(rng, 2048);
    this.costHistory = [];
    if (centers.rows === 0 || probes.rows === 0) return start;
    const n = probes.rows;
    const m = centers.rows;
    const gap = cdist(probes, centers);
    const radii = largest.slice();
    // Number of detectors that cover each probe.
    const count = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) if (gap.data[i * m + j]! <= radii[j]!) count[i]!++;
    }
    const value = new Float64Array(scales.length);
    const part = new Float64Array(scales.length);
    // Scales often tie exactly in value, and rounding then decides which one
    // wins. The gains are therefore added in the order of the Python
    // package, where NumPy computes `gain @ hits` in blocks of rows that hold
    // at most 8192 matrix entries (observed with the Accelerate BLAS).
    const block = Math.max(1, Math.floor(8192 / scales.length));
    for (let pass = 0; pass < optimizationIter; pass++) {
      let changed = false;
      for (let j = 0; j < m; j++) {
        value.fill(0);
        for (let begin = 0; begin < n; begin += block) {
          part.fill(0);
          const end = Math.min(n, begin + block);
          for (let i = begin; i < end; i++) {
            const reach = gap.data[i * m + j]!;
            // Leave detector j out; it is counted again below.
            if (reach <= radii[j]!) count[i]!--;
            const gain = count[i] === 0 ? 1.0 : -overlapCost;
            for (let s = 0; s < scales.length; s++) {
              if (reach <= largest[j]! * scales[s]!) part[s]! += gain;
            }
          }
          for (let s = 0; s < scales.length; s++) value[s]! += part[s]!;
        }
        const best = largest[j]! * scales[argmax(value)]!;
        if (best !== radii[j]) {
          changed = true;
          radii[j] = best;
        }
        for (let i = 0; i < n; i++) if (gap.data[i * m + j]! <= radii[j]!) count[i]!++;
      }
      let covered = 0;
      let repeated = 0;
      for (let i = 0; i < n; i++) {
        if (count[i]! > 0) covered += 1;
        repeated += Math.max(count[i]! - 1, 0);
      }
      this.costHistory.push(overlapCost * (repeated / n) - covered / n);
      if (!changed) break;
    }
    // Replace detectors without exclusive coverage by fresh ones.
    const useful = new Uint8Array(m);
    for (let i = 0; i < n; i++) {
      if (count[i] !== 1) continue;
      for (let j = 0; j < m; j++) if (gap.data[i * m + j]! <= radii[j]!) useful[j] = 1;
    }
    if (useful.some((flag) => flag !== 0)) {
      const fresh = space.sample(rng, this.budget);
      const points = Matrix.vstack([centers.filterRows(useful), fresh]);
      const size = concat(
        radii.filter((_, j) => useful[j]),
        space.clearance(fresh),
      );
      return this.mature(space, points, size);
    }
    return { centers, radii };
  }
}
