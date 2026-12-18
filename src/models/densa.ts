/** NSA with a Gaussian-mixture self region and a dynamic detector count. */

import { norm, uniqueRows } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { eigh } from "../core/linalg.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { quantile } from "../core/stats.js";
import type { Spheres } from "../base/nsa.js";
import { gaussianMixture, mixtureBic, mixturePredict, type GaussianMixture } from "../ml/gmm.js";
import type { SelfSpace } from "../space.js";
import { VDetector, type VDetectorParams } from "./v-detector.js";

/** Options of {@link DENSA}. */
export interface DENSAParams extends VDetectorParams {
  /**
   * Maximum number of mixture components; BIC picks the best count.
   *
   * @defaultValue 5
   */
  nComponents?: number;
  /**
   * Share of self samples allowed outside their own ellipsoid, in [0, 1).
   *
   * @defaultValue 0.05
   */
  boundaryQuantile?: number;
}

/** One ellipsoid of the self region of {@link DENSA}. */
export interface Ellipsoid {
  /** Center of the ellipsoid. */
  mean: Float64Array;
  /** Directions of the axes, one per column. */
  vectors: Matrix;
  /** Half-length of each axis. */
  axes: Float64Array;
}

/**
 * NSA with flexible self boundaries and a dynamic number of detectors.
 *
 * A Gaussian mixture models the self region, so its boundary follows the
 * shape of the data instead of being a union of equal balls. The region is
 * a set of ellipsoids scaled to hold `1 - boundaryQuantile` of their
 * samples. Detectors extend exactly to the nearest ellipsoid or self
 * sample. Generation stops when coverage is certified.
 *
 * Reference: S. Fouladvand, A. Osareh, B. Shadgar, M. Pavone and S.
 * Sharafi, "DENSA: An effective negative selection algorithm with flexible
 * boundaries for self-space and dynamic number of detectors," Engineering
 * Applications of Artificial Intelligence, 2017.
 */
export class DENSA extends VDetector {
  declare readonly params: Required<DENSAParams>;

  /** Fitted self model. Set by `fit`. */
  declare mixture: GaussianMixture;
  /**
   * Ellipsoids of the self region, one per mixture component that owns
   * self samples. Set by `fit`.
   */
  declare ellipsoids: Ellipsoid[];

  constructor(params: DENSAParams = {}) {
    super(withDefaults({ nComponents: 5, boundaryQuantile: 0.05 }, params));
  }

  protected override generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nComponents, boundaryQuantile } = this.params;
    if (!(boundaryQuantile >= 0 && boundaryQuantile < 1)) {
      throw new ValueError("boundaryQuantile must be in [0, 1)");
    }
    const samples = space.samples;
    const n = samples.rows;
    const d = samples.cols;
    const limit = Math.min(nComponents, uniqueRows(samples).rows.rows);
    // A mixture cannot be fitted to one sample, so it is used twice.
    const data = n > 1 ? samples : Matrix.vstack([samples, samples]);
    let best: GaussianMixture | null = null;
    let bestBic = Infinity;
    for (let k = 1; k <= limit; k++) {
      // Full covariances need enough samples per component.
      const covarianceType = n >= 2 * k * (d + 1) ? "full" : "diag";
      const model = gaussianMixture(data, k, rng, { covarianceType, regCovar: 1e-4 });
      const bic = mixtureBic(model, samples);
      if (best === null || bic < bestBic) {
        best = model;
        bestBic = bic;
      }
    }
    this.mixture = best!;
    this.buildEllipsoids(samples);
    return super.generate(space, rng);
  }

  /** Scale one ellipsoid per mixture component to hold its self samples. */
  protected buildEllipsoids(samples: Matrix): void {
    const { boundaryQuantile } = this.params;
    const model = this.mixture;
    const d = samples.cols;
    const owner = mixturePredict(model, samples);
    this.ellipsoids = [];
    for (let j = 0; j < model.means.rows; j++) {
      const mean = model.means.row(j).slice();
      let covariance: Matrix;
      if (model.covarianceType === "diag") {
        covariance = new Matrix(d, d);
        for (let c = 0; c < d; c++) covariance.set(c, c, model.covariances.get(j, c));
      } else {
        covariance = model.covariances[j]!;
      }
      const { values, vectors } = eigh(covariance);
      const sigma = values.map((value) => Math.sqrt(Math.max(value, 1e-12)));
      const members = samples.filterRows(Array.from(owner, (value) => value === j));
      if (members.rows === 0) continue;
      const z = project(members, mean, vectors);
      for (let i = 0; i < z.rows; i++) {
        const row = z.row(i);
        for (let c = 0; c < d; c++) row[c]! /= sigma[c]!;
      }
      const sizes = Float64Array.from({ length: z.rows }, (_, i) => norm(z.row(i)));
      const scale = quantile(sizes, 1 - boundaryQuantile);
      const axes = sigma.map((value) => Math.max(scale * value, 1e-6));
      this.ellipsoids.push({ mean, vectors, axes });
    }
  }

  protected override radii(space: SelfSpace, centers: Matrix): Float64Array {
    const radii = space.nearestDistance(centers);
    for (const { mean, vectors, axes } of this.ellipsoids) {
      const gap = ellipsoidDistance(project(centers, mean, vectors), axes);
      for (let i = 0; i < radii.length; i++) if (gap[i]! < radii[i]!) radii[i] = gap[i]!;
    }
    return radii;
  }
}

/** Coordinates of `points` along the columns of `vectors`, relative to `mean`. */
function project(points: Matrix, mean: ArrayLike<number>, vectors: Matrix): Matrix {
  const d = points.cols;
  const out = new Matrix(points.rows, d);
  for (let i = 0; i < points.rows; i++) {
    for (let k = 0; k < d; k++) {
      const gap = points.data[i * d + k]! - mean[k]!;
      for (let c = 0; c < d; c++) out.data[i * d + c]! += gap * vectors.data[k * d + c]!;
    }
  }
  return out;
}

/**
 * Distance from each point to an axis-aligned ellipsoid at the origin.
 *
 * Returns -1 for points inside. The nearest surface point is
 * `a_i^2 y_i / (t + a_i^2)` for the root `t` of a decreasing scalar
 * function, found by bisection.
 *
 * @param points Points, one per row.
 * @param axes Half-length of each axis of the ellipsoid.
 * @param nIter Number of bisection steps.
 */
export function ellipsoidDistance(
  points: Matrix,
  axes: ArrayLike<number>,
  nIter = 60,
): Float64Array {
  const d = points.cols;
  const out = new Float64Array(points.rows).fill(-1);
  const squared = Float64Array.from(axes, (value) => value * value);
  let longest = -Infinity;
  for (let c = 0; c < d; c++) if (axes[c]! > longest) longest = axes[c]!;
  for (let i = 0; i < points.rows; i++) {
    const y = points.row(i);
    let level = 0;
    for (let c = 0; c < d; c++) level += (y[c]! / axes[c]!) ** 2;
    if (!(level > 1)) continue;
    let low = 0;
    let high = norm(y) * longest;
    for (let step = 0; step < nIter; step++) {
      const t = (low + high) / 2;
      let value = 0;
      for (let c = 0; c < d; c++) value += ((axes[c]! * y[c]!) / (t + squared[c]!)) ** 2;
      if (value > 1) low = t;
      else high = t;
    }
    let total = 0;
    for (let c = 0; c < d; c++) {
      const gap = y[c]! - (squared[c]! * y[c]!) / (low + squared[c]!);
      total += gap * gap;
    }
    out[i] = Math.sqrt(total);
  }
  return out;
}
