/** Geometry of the bounded, scaled feature space that detectors live in. */

import { distancesTo, rowNorms } from "./core/array.js";
import { Matrix } from "./core/matrix.js";
import { NearestNeighbors, type Neighbors } from "./core/neighbors.js";
import { RandomState, checkRandomState, type RandomSeed } from "./core/random.js";
import { median, percentile } from "./core/stats.js";

/**
 * `max_j(radius_j - distance(point, center_j))` for each point.
 *
 * Positive values mean the point lies inside at least one sphere. Returns
 * `-Infinity` when there are no spheres.
 */
export function sphereMargin(
  points: Matrix,
  centers: Matrix,
  radii: ArrayLike<number>,
): Float64Array {
  const out = new Float64Array(points.rows).fill(-Infinity);
  const d = points.cols;
  for (let i = 0; i < points.rows; i++) {
    const pi = i * d;
    let best = -Infinity;
    for (let j = 0; j < centers.rows; j++) {
      const cj = j * d;
      let total = 0;
      for (let k = 0; k < d; k++) {
        const gap = points.data[pi + k]! - centers.data[cj + k]!;
        total += gap * gap;
      }
      const margin = radii[j]! - Math.sqrt(total);
      if (margin > best) best = margin;
    }
    out[i] = best;
  }
  return out;
}

/** Draw `rows` directions uniformly on the unit sphere. */
export function unitVectors(rng: RandomState, rows: number, cols: number): Matrix {
  const vectors = rng.normalMatrix(rows, cols);
  const norms = rowNorms(vectors);
  for (let i = 0; i < rows; i++) {
    const size = norms[i]! > 0 ? norms[i]! : 1;
    const row = vectors.row(i);
    for (let k = 0; k < cols; k++) row[k]! /= size;
  }
  return vectors;
}

/**
 * Mature candidates in order, skipping centers that are already covered.
 *
 * Candidates without a positive radius are rejected.
 *
 * @param limit Largest number of candidates to accept.
 * @param mature Centers and radii of existing detectors, if any.
 * @returns Indices of the accepted candidates.
 */
export function selectUncovered(
  centers: Matrix,
  radii: ArrayLike<number>,
  limit: number,
  mature?: { centers: Matrix; radii: ArrayLike<number> },
): Int32Array {
  const n = centers.rows;
  const d = centers.cols;
  const blocked = new Uint8Array(n);
  for (let i = 0; i < n; i++) blocked[i] = radii[i]! > 0 ? 0 : 1;
  if (mature && mature.centers.rows > 0) {
    const margin = sphereMargin(centers, mature.centers, mature.radii);
    for (let i = 0; i < n; i++) if (margin[i]! >= 0) blocked[i] = 1;
  }
  const accepted: number[] = [];
  for (let index = 0; index < n; index++) {
    if (accepted.length >= limit) break;
    if (blocked[index]) continue;
    accepted.push(index);
    const ci = index * d;
    const reach = radii[index]!;
    for (let other = index; other < n; other++) {
      if (blocked[other]) continue;
      const co = other * d;
      let total = 0;
      for (let k = 0; k < d; k++) {
        const gap = centers.data[co + k]! - centers.data[ci + k]!;
        total += gap * gap;
      }
      if (Math.sqrt(total) <= reach) blocked[other] = 1;
    }
  }
  return Int32Array.from(accepted);
}

/** Pick a subset of `points` whose balls of `radius` cover them all. */
export function greedyCover(points: Matrix, radius: number): Int32Array {
  const uncovered = new Uint8Array(points.rows).fill(1);
  const chosen: number[] = [];
  for (let index = 0; index < points.rows; index++) {
    if (!uncovered[index]) continue;
    chosen.push(index);
    const gap = distancesTo(points, points.row(index));
    for (let i = 0; i < points.rows; i++) if (!(gap[i]! > radius)) uncovered[i] = 0;
    uncovered[index] = 0;
  }
  return Int32Array.from(chosen);
}

/**
 * Self samples, their exclusion radius, and the box detectors live in.
 */
export class SelfSpace {
  /** Scaled self samples. */
  readonly samples: Matrix;
  /** Lower corner of the box. */
  low: Float64Array;
  /** Upper corner of the box. */
  high: Float64Array;
  /** Radius of the ball around each self sample that detectors may not enter. */
  readonly selfRadius: number;
  private readonly index: NearestNeighbors;

  /**
   * @param samples Scaled self samples, one per row.
   * @param selfRadius `null` uses the 90th percentile of nearest-neighbour
   * distances, limited so that at least half of the box stays open.
   * @param margin Expansion of the training bounds on every side.
   */
  constructor(samples: Matrix, selfRadius: number | null = null, margin = 0.5) {
    this.samples = samples;
    this.low = samples.columnMin().map((value) => value - margin);
    this.high = samples.columnMax().map((value) => value + margin);
    this.index = new NearestNeighbors(samples);
    this.selfRadius = selfRadius === null ? this.autoRadius() : Number(selfRadius);
  }

  get nFeatures(): number {
    return this.samples.cols;
  }

  /** Number of self samples. */
  get size(): number {
    return this.samples.rows;
  }

  /** A space with the samples where `keep` is truthy; radius and box are kept. */
  subset(keep: ArrayLike<boolean | number>): SelfSpace {
    const other = new SelfSpace(this.samples.filterRows(keep), this.selfRadius);
    other.low = this.low;
    other.high = this.high;
    return other;
  }

  private autoRadius(): number {
    if (this.samples.rows < 2) return 0.05;
    let radius = percentile(this.neighborDistance(1), 90);
    // Very few or very sparse samples would otherwise claim the whole box.
    const probes = this.sample(new RandomState(0), 256);
    radius = Math.min(radius, median(this.nearestDistance(probes)) / 2);
    return radius > 1e-12 ? radius : 0.05;
  }

  /** Distance from each self sample to its `k`-th other sample. */
  neighborDistance(k: number): Float64Array {
    k = Math.min(k, this.samples.rows - 1);
    if (k < 1) return new Float64Array(this.samples.rows).fill(0.05);
    const found = this.index.kneighbors(this.samples, k, true);
    const out = new Float64Array(this.samples.rows);
    for (let i = 0; i < out.length; i++) out[i] = found.distances.get(i, k - 1);
    return out;
  }

  /** Distances to, and indices of, the `k` nearest self samples of each point. */
  nearest(points: Matrix, k = 1): Neighbors {
    return this.index.kneighbors(points, Math.min(k, this.samples.rows));
  }

  /** Distance from each point to its nearest self sample. */
  nearestDistance(points: Matrix): Float64Array {
    return this.index.nearest(points).distance;
  }

  /** Index of the self sample nearest to each point. */
  nearestIndex(points: Matrix): Int32Array {
    return this.index.nearest(points).index;
  }

  /** Largest self-tolerant radius at each point (negative if none). */
  clearance(points: Matrix): Float64Array {
    if (points.rows === 0) return new Float64Array(0);
    const out = this.index.nearest(points).distance;
    for (let i = 0; i < out.length; i++) out[i]! -= this.selfRadius;
    return out;
  }

  /** Draw `size` points uniformly from the box. */
  sample(rng: RandomState, size: number): Matrix {
    return rng.uniformMatrix(Math.trunc(size), this.low, this.high);
  }

  /** Copy of `points` with every coordinate limited to the box. */
  clip(points: Matrix): Matrix {
    const out = points.copy();
    const d = out.cols;
    for (let i = 0; i < out.data.length; i++) {
      const j = i % d;
      const value = out.data[i]!;
      out.data[i] =
        value < this.low[j]! ? this.low[j]! : value > this.high[j]! ? this.high[j]! : value;
    }
    return out;
  }

  /** How far each point is beyond the box; negative when inside. */
  outside(points: Matrix): Float64Array {
    const out = new Float64Array(points.rows);
    const d = points.cols;
    for (let i = 0; i < points.rows; i++) {
      let worst = -Infinity;
      for (let j = 0; j < d; j++) {
        const value = points.data[i * d + j]!;
        const beyond = Math.max(this.low[j]! - value, value - this.high[j]!);
        if (beyond > worst) worst = beyond;
      }
      out[i] = worst;
    }
    return out;
  }

  /** Unit directions pointing away from the `k` nearest self samples. */
  awayFromSelf(points: Matrix, k = 1): Matrix {
    const found = this.nearest(points, k);
    const d = points.cols;
    const out = new Matrix(points.rows, d);
    for (let i = 0; i < points.rows; i++) {
      const row = out.row(i);
      for (let s = 0; s < found.k; s++) {
        const neighbor = this.samples.row(found.indices[i * found.k + s]!);
        for (let c = 0; c < d; c++) row[c]! += neighbor[c]!;
      }
      let total = 0;
      for (let c = 0; c < d; c++) {
        row[c] = points.data[i * d + c]! - row[c]! / found.k;
        total += row[c]! * row[c]!;
      }
      const size = Math.sqrt(total);
      const divisor = size > 1e-12 ? size : 1;
      for (let c = 0; c < d; c++) row[c]! /= divisor;
    }
    return out;
  }

  /** Uniform points outside every self ball (possibly fewer than `size`). */
  nonselfProbes(rng: RandomState, size: number, maxRounds = 20): Matrix {
    const kept: Matrix[] = [];
    let total = 0;
    for (let round = 0; round < maxRounds; round++) {
      const points = this.sample(rng, size);
      const clearance = this.clearance(points);
      const open = points.filterRows(Array.from(clearance, (value) => value > 0));
      kept.push(open);
      total += open.rows;
      if (total >= size) break;
    }
    return Matrix.vstack(kept, this.nFeatures).sliceRows(0, size);
  }

  /**
   * Radius at which `nDetectors` equal spheres tile the box.
   *
   * Each sphere circumscribes a cube, as in Gonzalez et al. (2003). The
   * value is capped by the median clearance so that high-dimensional spaces
   * still admit tolerant detectors. A given `radius` is returned unchanged.
   */
  packingRadius(rng: RandomState, nDetectors: number, radius: number | null = null): number {
    if (radius !== null) return Number(radius);
    const d = this.nFeatures;
    let logSide = 0;
    for (let j = 0; j < d; j++) logSide += Math.log(Math.max(this.high[j]! - this.low[j]!, 1e-12));
    logSide = logSide / d - Math.log(nDetectors) / d;
    const ideal = (Math.sqrt(d) / 2) * Math.exp(logSide);
    const clearance = this.clearance(this.sample(rng, 512)).filter((value) => value > 0);
    const cap = clearance.length > 0 ? median(clearance) : ideal;
    return Math.min(ideal, cap);
  }
}

/** A fitted detector, as far as {@link estimateCoverage} needs it. */
export interface CoverageTarget {
  readonly space: SelfSpace;
  scoreScaled(Z: Matrix): Float64Array;
}

/**
 * Estimate the share of bounded non-self space a detector recognises.
 *
 * Uniform points are drawn from the fitted box, points inside a self ball
 * are discarded, and the fraction of the rest with a positive score is
 * returned. This is geometric coverage, not recall on real anomalies.
 */
export function estimateCoverage(
  detector: CoverageTarget,
  nSamples = 2048,
  randomState: RandomSeed = null,
): number {
  const probes = detector.space.nonselfProbes(checkRandomState(randomState), nSamples);
  if (probes.rows === 0) return NaN;
  const scores = detector.scoreScaled(probes);
  let hits = 0;
  for (let i = 0; i < scores.length; i++) if (scores[i]! > 0) hits++;
  return hits / scores.length;
}
