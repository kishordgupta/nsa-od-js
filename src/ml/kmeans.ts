/** K-means clustering, in the manner of scikit-learn's `KMeans`. */

import { squaredDistance } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import type { RandomState } from "../core/random.js";
import { searchSorted } from "../core/stats.js";

/** Options of {@link kmeans}. */
export interface KMeansOptions {
  /** Number of restarts; the result with the lowest inertia is kept. @defaultValue 1 */
  nInit?: number;
  /** Largest number of iterations per restart. @defaultValue 300 */
  maxIter?: number;
  /** Relative tolerance on the movement of the centers. @defaultValue 1e-4 */
  tol?: number;
}

/** Result of {@link kmeans}. */
export interface KMeansResult {
  /** Cluster centers, one per row. */
  centers: Matrix;
  /** Cluster of each sample. */
  labels: Int32Array;
  /** Sum of squared distances of the samples to their centers. */
  inertia: number;
}

/** Index of, and squared distance to, the nearest center of every sample. */
export function nearestCenters(
  X: Matrix,
  centers: Matrix,
): { labels: Int32Array; distances: Float64Array } {
  const labels = new Int32Array(X.rows);
  const distances = new Float64Array(X.rows);
  for (let i = 0; i < X.rows; i++) {
    const row = X.row(i);
    let best = Infinity;
    let bestIndex = 0;
    for (let c = 0; c < centers.rows; c++) {
      const gap = squaredDistance(row, centers.row(c));
      if (gap < best) {
        best = gap;
        bestIndex = c;
      }
    }
    labels[i] = bestIndex;
    distances[i] = best;
  }
  return { labels, distances };
}

/**
 * K-means++ seeding, with the greedy local trials of scikit-learn. The
 * random draws are made in the same way and order as scikit-learn makes
 * them.
 */
function seed(X: Matrix, k: number, rng: RandomState): Matrix {
  const n = X.rows;
  const centers = new Matrix(k, X.cols);
  const trials = 2 + Math.floor(Math.log(k));
  // scikit-learn draws the first center with `choice(n, p=uniform)`.
  centers.setRow(0, X.row(Math.min(Math.floor(rng.random() * n), n - 1)));
  const closest = new Float64Array(n);
  let potential = 0;
  for (let i = 0; i < n; i++) {
    closest[i] = squaredDistance(X.row(i), centers.row(0));
    potential += closest[i]!;
  }
  const cumulative = new Float64Array(n);
  for (let c = 1; c < k; c++) {
    // Candidates are drawn in proportion to the squared distance to the
    // nearest center chosen so far.
    let total = 0;
    for (let i = 0; i < n; i++) {
      total += closest[i]!;
      cumulative[i] = total;
    }
    let bestIndex = -1;
    let bestPotential = Infinity;
    let bestClosest = closest;
    const draws = rng.uniformArray(trials);
    for (let t = 0; t < trials; t++) {
      const candidate = Math.min(searchSorted(cumulative, draws[t]! * potential), n - 1);
      const updated = new Float64Array(n);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        updated[i] = Math.min(closest[i]!, squaredDistance(X.row(i), X.row(candidate)));
        sum += updated[i]!;
      }
      if (sum < bestPotential) {
        bestPotential = sum;
        bestIndex = candidate;
        bestClosest = updated;
      }
    }
    centers.setRow(c, X.row(bestIndex));
    closest.set(bestClosest);
    potential = bestPotential;
  }
  return centers;
}

function lloyd(X: Matrix, start: Matrix, maxIter: number, tolerance: number): KMeansResult {
  const k = start.rows;
  const d = X.cols;
  let centers = start;
  let assigned = nearestCenters(X, centers);
  for (let iteration = 0; iteration < maxIter; iteration++) {
    const next = new Matrix(k, d);
    const counts = new Int32Array(k);
    for (let i = 0; i < X.rows; i++) {
      const row = next.row(assigned.labels[i]!);
      counts[assigned.labels[i]!]!++;
      for (let j = 0; j < d; j++) row[j]! += X.data[i * d + j]!;
    }
    // An empty cluster takes the sample that is farthest from its center.
    const taken = new Set<number>();
    for (let c = 0; c < k; c++) {
      if (counts[c]! > 0) {
        const row = next.row(c);
        for (let j = 0; j < d; j++) row[j]! /= counts[c]!;
        continue;
      }
      let far = -1;
      for (let i = 0; i < X.rows; i++) {
        if (!taken.has(i) && (far < 0 || assigned.distances[i]! > assigned.distances[far]!))
          far = i;
      }
      taken.add(far);
      next.setRow(c, X.row(far));
    }
    let shift = 0;
    for (let c = 0; c < k; c++) shift += squaredDistance(centers.row(c), next.row(c));
    centers = next;
    const previous = assigned.labels;
    assigned = nearestCenters(X, centers);
    let same = true;
    for (let i = 0; same && i < previous.length; i++) same = previous[i] === assigned.labels[i];
    if (same || shift <= tolerance) break;
  }
  let inertia = 0;
  for (let i = 0; i < X.rows; i++) inertia += assigned.distances[i]!;
  return { centers, labels: assigned.labels, inertia };
}

/**
 * Cluster the rows of `X` into `k` groups.
 *
 * The algorithm is that of scikit-learn's `KMeans` (k-means++ seeding with
 * local trials, Lloyd iterations), and it draws random numbers in the same
 * way, so it finds the same clusters for the same generator state.
 */
export function kmeans(
  X: Matrix,
  k: number,
  rng: RandomState,
  options: KMeansOptions = {},
): KMeansResult {
  const { nInit = 1, maxIter = 300, tol = 1e-4 } = options;
  if (!Number.isInteger(k) || k < 1 || k > X.rows) {
    throw new ValueError(`kmeans needs 1 <= k <= ${X.rows} clusters, got: ${k}`);
  }
  // As in scikit-learn, the tolerance is relative to the variance of the data.
  const center = X.columnMean();
  let variance = 0;
  for (let i = 0; i < X.rows; i++) variance += squaredDistance(X.row(i), center);
  const tolerance = (tol * variance) / (X.rows * X.cols);
  let best: KMeansResult | null = null;
  for (let run = 0; run < nInit; run++) {
    const result = lloyd(X, seed(X, k, rng), maxIter, tolerance);
    if (best === null || result.inertia < best.inertia) best = result;
  }
  return best!;
}
