/** Self-adaptive NSA: adaptive self profile and growing detectors. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { distancesTo } from "../core/array.js";
import type { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { median } from "../core/stats.js";
import { argsortQuick } from "../ml/quicksort.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link ANSA}. */
export interface ANSAParams extends SphereParams {
  /** Attempts to move and enlarge each detector. @defaultValue 10 */
  growthSteps?: number;
}

/**
 * NSA that adapts the self radii and grows its detectors.
 *
 * The self profile is built from part of the self set. Each chosen sample
 * gets a radius matched to its local density and large enough to contain
 * the samples it stands for. Detectors then move away from the profile
 * while doing so lets them grow.
 *
 * Reference: J. Zeng et al., "A self-adaptive negative selection algorithm
 * used for anomaly detection," Progress in Natural Science, 2009.
 */
export class ANSA extends BaseSphereNSA {
  declare readonly params: Required<ANSAParams>;

  /** Centers of the adaptive self profile. Set by `fit`. */
  declare profileCenters: Matrix;
  /** Radii of the adaptive self profile. Set by `fit`. */
  declare profileRadii: Float64Array;

  constructor(params: ANSAParams = {}) {
    super(withDefaults({ growthSteps: 10 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const selfRadii = adaptiveRadii(space);
    const chosen = cover(space.samples, selfRadii);
    const profile = space.samples.selectRows(chosen);
    const profileRadii = Float64Array.from(chosen, (index) => selfRadii[index]!);
    this.profileCenters = profile;
    this.profileRadii = profileRadii;
    const d = space.nFeatures;

    /** Largest radius allowed at `point`, and the profile ball that limits it. */
    const allowed = (point: ArrayLike<number>): [number, number] => {
      let best = Infinity;
      let nearest = 0;
      for (let j = 0; j < profile.rows; j++) {
        let total = 0;
        for (let k = 0; k < d; k++) total += (point[k]! - profile.data[j * d + k]!) ** 2;
        const gap = Math.sqrt(total) - profileRadii[j]!;
        if (gap < best) {
          best = gap;
          nearest = j;
        }
      }
      return [best, nearest];
    };

    const drawn = space.sample(rng, this.budget);
    const open: number[] = [];
    const openSize: number[] = [];
    const openNearest: number[] = [];
    for (let i = 0; i < drawn.rows; i++) {
      const [gap, index] = allowed(drawn.row(i));
      if (gap > 0) {
        open.push(i);
        openSize.push(gap);
        openNearest.push(index);
      }
    }
    const points = drawn.selectRows(open);
    const size = Float64Array.from(openSize);
    const nearest = Int32Array.from(openNearest);
    let step = size.length > 0 ? 0.5 * median(size) : 0.0;
    const target = new Float64Array(d);
    for (let attempt = 0; attempt < this.params.growthSteps; attempt++) {
      // Half the candidates grow; the rest keep covering the boundary.
      for (let i = 0; i < points.rows; i += 2) {
        const point = points.row(i);
        const anchor = profile.row(nearest[i]!);
        let total = 0;
        for (let k = 0; k < d; k++) total += (point[k]! - anchor[k]!) ** 2;
        const length = Math.max(Math.sqrt(total), 1e-12);
        for (let k = 0; k < d; k++) {
          const value = point[k]! + step * ((point[k]! - anchor[k]!) / length);
          target[k] = Math.min(Math.max(value, space.low[k]!), space.high[k]!);
        }
        const [gap, index] = allowed(target);
        if (gap > size[i]!) {
          points.setRow(i, target);
          size[i] = gap;
          nearest[i] = index;
        }
      }
      step *= 0.7;
    }
    return this.mature(space, points, size);
  }
}

/** Self radius per sample: wider where the self set is sparse. */
export function adaptiveRadii(space: SelfSpace, k = 3, low = 0.5, high = 2.0): Float64Array {
  const local = space.neighborDistance(k);
  const scale = median(local);
  return local.map((value) => {
    const ratio = scale > 1e-12 ? value / scale : 1;
    return space.selfRadius * Math.min(Math.max(ratio, low), high);
  });
}

/** Choose samples whose own balls cover the whole self set. */
function cover(points: Matrix, radii: Float64Array): Int32Array {
  const uncovered = new Uint8Array(points.rows).fill(1);
  let left = points.rows;
  const chosen: number[] = [];
  // NumPy's default sort decides the order of equal radii, as in the Python package.
  for (const index of argsortQuick(radii.map((value) => -value))) {
    if (!uncovered[index]) continue;
    chosen.push(index);
    const gap = distancesTo(points, points.row(index));
    for (let i = 0; i < points.rows; i++) {
      if (uncovered[i] && (i === index || !(gap[i]! > radii[index]!))) {
        uncovered[i] = 0;
        left--;
      }
    }
    if (left === 0) break;
  }
  return Int32Array.from(chosen);
}
