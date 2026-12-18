/** NSA with bidirectional inhibition. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argsort, distance, distancesTo, rowNorms, take } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";
import { edgeVectors } from "./boundary-v-detector.js";
import { overlap } from "./reduced-overlap-nsa.js";

/** Options of {@link BIORVNSA}. */
export interface BIORVNSAParams extends SphereParams {
  /**
   * Largest relative reduction of the self radius at the edge, in [0, 1].
   *
   * @defaultValue 0.5
   */
  edgeInhibition?: number;
  /**
   * Detectors overlapping a larger one by more than this, in (0, 1], are
   * removed.
   *
   * @defaultValue 0.7
   */
  maxOverlap?: number;
}

/**
 * Bidirectional-inhibition optimisation r-variable NSA.
 *
 * Inhibition works in two directions. *Self-set edge inhibition* shrinks
 * the radius of self samples on the edge of the self region, which opens
 * the pockets next to the boundary. *Detector self-inhibition* removes
 * detectors that mostly repeat a larger one.
 *
 * Reference: L. Cui, D. Pi and C. Chen, "BIORV-NSA: Bidirectional
 * inhibition optimization r-variable negative selection algorithm and its
 * application," Applied Soft Computing, 2015.
 */
export class BIORVNSA extends BaseSphereNSA {
  declare readonly params: Required<BIORVNSAParams>;

  /** Candidates removed by detector self-inhibition. Set by `fit`. */
  declare nInhibited: number;

  constructor(params: BIORVNSAParams = {}) {
    super(withDefaults({ edgeInhibition: 0.5, maxOverlap: 0.7 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, edgeInhibition, maxOverlap } = this.params;
    if (!(edgeInhibition >= 0 && edgeInhibition <= 1)) {
      throw new ValueError("edgeInhibition must be in [0, 1]");
    }
    const edge = rowNorms(edgeVectors(space));
    const selfRadii = edge.map((size) => space.selfRadius * (1 - edgeInhibition * size));
    let widest = -Infinity;
    for (const value of selfRadii) if (value > widest) widest = value;

    const points = space.sample(rng, this.budget);
    const n = points.rows;
    const found = space.nearest(points, Math.min(8, space.size));
    const k = found.k;
    const radii = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let best = Infinity;
      for (let s = 0; s < k; s++) {
        const limit = found.distances.data[i * k + s]! - selfRadii[found.indices[i * k + s]!]!;
        if (limit < best) best = limit;
      }
      // Selves beyond the k nearest are at least as far as the k-th one.
      if (k < space.size) best = Math.min(best, found.distances.data[i * k + k - 1]! - widest);
      radii[i] = best;
    }

    const chosen: number[] = [];
    const isChosen = new Uint8Array(n);
    const alive = Uint8Array.from(radii, (value) => (value > 0 ? 1 : 0));
    this.nInhibited = 0;
    for (let i = 0; i < n; i++) {
      if (chosen.length >= nDetectors) break;
      if (!alive[i]) continue;
      chosen.push(i);
      isChosen[i] = 1;
      const gap = distancesTo(points, points.row(i));
      for (let other = 0; other < n; other++) {
        if (
          alive[other] &&
          !isChosen[other] &&
          radii[other]! <= radii[i]! &&
          overlap(gap[other]!, radii[i]!, radii[other]!) > maxOverlap
        ) {
          alive[other] = 0;
          this.nInhibited += 1;
        }
      }
    }
    // A late, large detector may still dominate earlier, smaller ones.
    const keep: number[] = [];
    for (const position of argsort(take(radii, chosen), true)) {
      const i = chosen[position]!;
      const repeats = keep.some(
        (other) =>
          overlap(distance(points.row(other), points.row(i)), radii[other]!, radii[i]!) >
          maxOverlap,
      );
      if (!repeats) keep.push(i);
    }
    this.nInhibited += chosen.length - keep.length;
    return { centers: points.selectRows(keep), radii: take(radii, keep) };
  }
}
