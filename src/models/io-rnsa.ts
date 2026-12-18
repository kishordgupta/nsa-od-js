/** Immune-optimisation NSA with layered candidate generation. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { concat, norm } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { argsortQuick } from "../ml/quicksort.js";
import { selectUncovered, unitVectors, type SelfSpace } from "../space.js";

/** Options of {@link IORNSA}. */
export interface IORNSAParams extends SphereParams {
  /**
   * Number of layers.
   *
   * @defaultValue 6
   */
  nLevels?: number;
  /**
   * Clones of each selected candidate.
   *
   * @defaultValue 4
   */
  nClones?: number;
}

/** `num` values from `start` to `stop`, evenly spaced, like `numpy.linspace`. */
function linspace(start: number, stop: number, num: number): Float64Array {
  const out = new Float64Array(num);
  if (num === 0) return out;
  const step = num > 1 ? (stop - start) / (num - 1) : 0;
  for (let i = 0; i < num; i++) out[i] = i * step + start;
  if (num > 1) out[num - 1] = stop;
  return out;
}

/**
 * `num` values from `start` to `stop`, evenly spaced on a log scale, like
 * `numpy.geomspace` for positive ends.
 */
function geomspace(start: number, stop: number, num: number): Float64Array {
  const out = linspace(Math.log10(start), Math.log10(stop), num).map((value) => 10 ** value);
  if (num > 0) out[0] = start;
  if (num > 1) out[num - 1] = stop;
  return out;
}

/**
 * Immune-optimisation real-valued NSA.
 *
 * Candidates are generated in layers around the self samples, from far to
 * near. In each layer the candidates with the largest radii are cloned and
 * mutated, and the survivors that cover new space join the detector set.
 * Far layers give few large detectors; near layers close the holes at the
 * self boundary.
 *
 * Reference: X. Xiao, T. Li and R. Zhang, "An immune optimization based
 * real-valued negative selection algorithm," Applied Intelligence, 2015.
 */
export class IORNSA extends BaseSphereNSA {
  declare readonly params: Required<IORNSAParams>;

  /** Detectors matured in each layer, far to near. Set by `fit`. */
  declare levelSizes: number[];

  constructor(params: IORNSAParams = {}) {
    super(withDefaults({ nLevels: 6, nClones: 4 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors, nLevels, nClones } = this.params;
    const d = space.nFeatures;
    const far = norm(space.high.map((value, j) => value - space.low[j]!)) / 2;
    const near = Math.max(space.selfRadius, 1e-3 * far);
    const shells = geomspace(far, near, nLevels);
    let centers = Matrix.empty(d);
    let radii: Float64Array = new Float64Array(0);
    this.levelSizes = [];
    const budget = Math.max(
      32,
      Math.floor(this.budget / (nLevels * (1 + Math.floor(nClones / 2)))),
    );
    for (let level = 0; level < nLevels; level++) {
      const shell = shells[level]!;
      const origin = space.samples.selectRows(rng.randintArray(budget, 0, space.size));
      const reach = rng.uniformArray(budget, 1, 2).map((value) => shell * value);
      const first = unitVectors(rng, budget, d);
      for (let i = 0; i < budget; i++) {
        for (let k = 0; k < d; k++) {
          first.data[i * d + k] = origin.data[i * d + k]! + reach[i]! * first.data[i * d + k]!;
        }
      }
      const candidates = space.clip(first);
      // Clone the better half; better candidates mutate less.
      const affinity = space.clearance(candidates);
      const best = argsortQuick(affinity.map((value) => -value));
      const elite = candidates.selectRows(best.slice(0, Math.floor((budget + 1) / 2)));
      const rank = linspace(0.1, 0.5, elite.rows);
      const clones = unitVectors(rng, elite.rows * nClones, d);
      for (let i = 0; i < clones.rows; i++) {
        const parent = Math.floor(i / nClones);
        const scale = rank[parent]! * shell;
        for (let k = 0; k < d; k++) {
          clones.data[i * d + k] = elite.data[parent * d + k]! + scale * clones.data[i * d + k]!;
        }
      }
      const all = Matrix.vstack([candidates, space.clip(clones)]);
      const points = all.selectRows(rng.permutation(all.rows));
      const size = space.clearance(points);
      const quota = Math.floor((nDetectors - centers.rows) / (nLevels - level));
      const keep = selectUncovered(points, size, quota, { centers, radii });
      centers = Matrix.vstack([centers, points.selectRows(keep)]);
      radii = concat(
        radii,
        Float64Array.from(keep, (i) => size[i]!),
      );
      this.levelSizes.push(keep.length);
    }
    return { centers, radii };
  }
}
