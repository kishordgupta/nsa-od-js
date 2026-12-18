/** Local outlier factor, in the manner of scikit-learn's `LocalOutlierFactor`. */

import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { NearestNeighbors, type Neighbors } from "../core/neighbors.js";
import { pairwiseMean } from "./pairwise.js";

/** A fitted local outlier factor; plain data, made by {@link fitLof}. */
export interface LofModel {
  /** The samples the model was fitted on, one per row. */
  samples: Matrix;
  /** Number of neighbours actually used: at most `samples.rows - 1`. */
  nNeighbors: number;
  /** Distance from each sample to its `nNeighbors`-th nearest other sample. */
  kDistance: Float64Array;
  /** Local reachability density of each sample. */
  lrd: Float64Array;
  /**
   * Opposite of the local outlier factor of each sample (scikit-learn's
   * `negative_outlier_factor_`). Inliers are near -1; outliers are lower.
   */
  negativeOutlierFactor: Float64Array;
}

/** Local reachability density of each query point, from its neighbours. */
function reachabilityDensity(found: Neighbors, kDistance: Float64Array): Float64Array {
  const k = found.k;
  const rows = found.distances.rows;
  const out = new Float64Array(rows);
  const reach = new Float64Array(k);
  for (let i = 0; i < rows; i++) {
    for (let s = 0; s < k; s++) {
      reach[s] = Math.max(found.distances.data[i * k + s]!, kDistance[found.indices[i * k + s]!]!);
    }
    out[i] = 1 / (pairwiseMean(reach, 0, k) + 1e-10);
  }
  return out;
}

/** `-mean(lrd of the neighbours / lrd of the point)` for each query point. */
function negativeFactor(found: Neighbors, lrd: Float64Array, own: Float64Array): Float64Array {
  const k = found.k;
  const out = new Float64Array(own.length);
  const ratio = new Float64Array(k);
  for (let i = 0; i < own.length; i++) {
    for (let s = 0; s < k; s++) ratio[s] = lrd[found.indices[i * k + s]!]! / own[i]!;
    out[i] = -pairwiseMean(ratio, 0, k);
  }
  return out;
}

/**
 * Fit a local outlier factor on `X`.
 *
 * The local outlier factor of a point compares the density of the samples
 * around it with the density around its neighbours. Distances are
 * Euclidean. Neighbours are found by exhaustive search, which gives the
 * same distances as the k-d tree that scikit-learn uses when `nNeighbors`
 * is below half of the number of samples.
 *
 * Reference: M. M. Breunig, H.-P. Kriegel, R. T. Ng and J. Sander, "LOF:
 * identifying density-based local outliers," ACM SIGMOD, 2000.
 *
 * @param X Samples, one per row; at least two.
 * @param nNeighbors Number of neighbours. Values above `X.rows - 1` are
 * lowered to that.
 */
export function fitLof(X: Matrix, nNeighbors = 20): LofModel {
  if (X.rows < 2) throw new ValueError("The local outlier factor needs at least 2 samples");
  if (!Number.isInteger(nNeighbors) || nNeighbors < 1) {
    throw new ValueError(`nNeighbors must be a positive integer, got: ${String(nNeighbors)}`);
  }
  const k = Math.max(1, Math.min(nNeighbors, X.rows - 1));
  const found = new NearestNeighbors(X).kneighbors(X, k, true);
  const kDistance = new Float64Array(X.rows);
  for (let i = 0; i < X.rows; i++) kDistance[i] = found.distances.data[i * k + k - 1]!;
  const lrd = reachabilityDensity(found, kDistance);
  return {
    samples: X,
    nNeighbors: k,
    kDistance,
    lrd,
    negativeOutlierFactor: negativeFactor(found, lrd, lrd),
  };
}

/**
 * Opposite of the local outlier factor of new points (scikit-learn's
 * `score_samples` with `novelty=True`). Higher is more normal: inliers are
 * near -1 and outliers are lower.
 *
 * The points must not be the fitted samples: a fitted sample would count
 * as its own neighbour. Use `model.negativeOutlierFactor` for those.
 */
export function lofScoreSamples(model: LofModel, X: Matrix): Float64Array {
  const found = new NearestNeighbors(model.samples).kneighbors(X, model.nNeighbors);
  const lrd = reachabilityDensity(found, model.kDistance);
  return negativeFactor(found, model.lrd, lrd);
}
