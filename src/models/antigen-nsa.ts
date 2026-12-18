/** NSA guided by the density of the antigen space. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argsort } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { quantile } from "../core/stats.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link AntigenNSA}. */
export interface AntigenNSAParams extends SphereParams {
  /**
   * Share of candidates drawn by density, in [0, 1]. The rest stay uniform
   * so remote space is still covered.
   *
   * @defaultValue 0.7
   */
  densityWeight?: number;
}

/** `log(exp(a) + exp(b))` without overflow, like `numpy.logaddexp`. */
function logAddExp(a: number, b: number): number {
  if (a === b) return a + Math.LN2;
  const gap = a - b;
  if (gap > 0) return a + Math.log1p(Math.exp(-gap));
  if (gap <= 0) return b + Math.log1p(Math.exp(gap));
  return gap;
}

/**
 * Antigen-space-density NSA.
 *
 * Anomalies that matter are usually near normal behaviour, not in remote
 * corners of the space. Candidates are resampled in proportion to the
 * density of antigens (training samples) around them, so most detectors
 * mature in non-self space next to dense self regions.
 *
 * Reference: T. Yang, W. Chen and T. Li, "An antigen space density based
 * real-value negative selection algorithm," Applied Soft Computing, 2017.
 */
export class AntigenNSA extends BaseSphereNSA {
  declare readonly params: Required<AntigenNSAParams>;

  constructor(params: AntigenNSAParams = {}) {
    super(withDefaults({ densityWeight: 0.7 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { densityWeight } = this.params;
    if (!(densityWeight >= 0 && densityWeight <= 1)) {
      throw new ValueError("densityWeight must be in [0, 1]");
    }
    const drawn = space.sample(rng, 2 * this.budget);
    const pool = drawn.filterRows(Array.from(space.clearance(drawn), (value) => value > 0));
    const n = pool.rows;
    if (n === 0) return { centers: pool, radii: new Float64Array(0) };
    const found = space.nearest(pool, 10);
    const k = found.k;
    const nearest = found.distances.column(0);
    const bandwidth = Math.max(quantile(nearest, 0.2), space.selfRadius);
    const logDensity = new Float64Array(n);
    let top = -Infinity;
    for (let i = 0; i < n; i++) {
      let total = -0.5 * (found.distances.data[i * k]! / bandwidth) ** 2;
      for (let s = 1; s < k; s++) {
        total = logAddExp(total, -0.5 * (found.distances.data[i * k + s]! / bandwidth) ** 2);
      }
      logDensity[i] = total;
      if (total > top) top = total;
    }
    const density = logDensity.map((value) => Math.exp(value - top));
    let mass = 0;
    for (let i = 0; i < n; i++) mass += density[i]!;
    // Gumbel keys give a weighted random order without replacement.
    const keys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const weight = (densityWeight * density[i]!) / mass + (1 - densityWeight) / n;
      keys[i] = Math.log(weight) + rng.gumbel();
    }
    const order = argsort(keys, true).slice(0, this.budget);
    return this.mature(space, pool.selectRows(order));
  }
}
