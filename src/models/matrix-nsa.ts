/** NSA on a matrix representation of the samples. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { uniqueRows } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link MatrixNSA}. */
export interface MatrixNSAParams extends NSAParams {
  /**
   * Number of detectors to keep.
   *
   * @defaultValue 128
   */
  nDetectors?: number;
  /**
   * Levels per feature.
   *
   * @defaultValue 8
   */
  nGrid?: number;
  /**
   * Candidate budget; `null` uses `max(2000, 20 * nDetectors)`.
   *
   * @defaultValue null
   */
  maxCandidates?: number | null;
}

/**
 * Matrix NSA.
 *
 * Each sample becomes a (features x levels) matrix with one row per
 * feature, marking the level its value falls into. The affinity of two
 * matrices is their normalised inner product, so many samples and detectors
 * are compared in one matrix multiplication. Each detector's activation
 * threshold is set just above its highest affinity to any self sample.
 *
 * Only the abstract idea of the published method was available to us. The
 * graded rows (1 for the same level, 0.5 for a neighbouring one) and the
 * per-detector thresholds are our choices.
 *
 * Reference: Z. Yi, X. Mu, L. Zhang and P. Zhao, "A matrix negative
 * selection algorithm for anomaly detection," IEEE CEC, 2008.
 */
export class MatrixNSA extends BaseNSA {
  declare readonly params: Required<MatrixNSAParams>;

  /** Level of each feature for every detector, one per row. Set by `fit`. */
  declare detectors: Matrix;
  /** Affinity above which a detector fires. Set by `fit`. */
  declare affinityThresholds: Float64Array;
  /** Number of detectors kept. Set by `fit`. */
  declare detectorCount: number;

  constructor(params: MatrixNSAParams = {}) {
    super(withDefaults({ nDetectors: 128, nGrid: 8, maxCandidates: null }, params));
  }

  /** Level of each feature of scaled points. */
  protected levels(Z: Matrix): Matrix {
    const { low, high } = this.space;
    const { nGrid } = this.params;
    const d = Z.cols;
    const out = new Matrix(Z.rows, d);
    for (let j = 0; j < d; j++) {
      const side = Math.max(high[j]! - low[j]!, 1e-12);
      for (let i = 0; i < Z.rows; i++) {
        const level = Math.floor(((Z.data[i * d + j]! - low[j]!) / side) * nGrid);
        out.data[i * d + j] = Math.min(Math.max(level, 0), nGrid - 1);
      }
    }
    return out;
  }

  /**
   * Affinity of every point (rows) to every detector (columns).
   *
   * It is the inner product of the graded matrix of the point and the
   * matrix of the detector, divided by the number of features: a feature
   * adds 1 for the same level and 0.5 for a neighbouring one.
   */
  protected affinity(Z: Matrix, detectors: Matrix): Matrix {
    const levels = this.levels(Z);
    const d = Z.cols;
    const out = new Matrix(Z.rows, detectors.rows);
    for (let i = 0; i < Z.rows; i++) {
      for (let j = 0; j < detectors.rows; j++) {
        let total = 0;
        for (let k = 0; k < d; k++) {
          const gap = Math.abs(levels.data[i * d + k]! - detectors.data[j * d + k]!);
          if (gap === 0) total += 1;
          else if (gap === 1) total += 0.5;
        }
        out.data[i * detectors.rows + j] = total / d;
      }
    }
    return out;
  }

  protected fitDetectors(space: SelfSpace, rng: RandomState): void {
    const { nDetectors } = this.params;
    const budget = this.params.maxCandidates || Math.max(2000, 20 * nDetectors);
    const candidates = uniqueRows(this.levels(space.sample(rng, budget))).rows;
    const highest = new Float64Array(candidates.rows);
    for (let start = 0; start < space.samples.rows; start += 1024) {
      const block = this.affinity(space.samples.sliceRows(start, start + 1024), candidates);
      for (let i = 0; i < block.rows; i++) {
        for (let j = 0; j < block.cols; j++) {
          const value = block.data[i * block.cols + j]!;
          if (value > highest[j]!) highest[j] = value;
        }
      }
    }
    // Affinities move in steps of 0.5 / d, so this sits between steps.
    const thresholds = highest.map((value) => value + 0.25 / space.nFeatures);
    const tolerant: number[] = [];
    for (let j = 0; j < thresholds.length; j++) if (thresholds[j]! < 1) tolerant.push(j);
    if (tolerant.length === 0) {
      throw new ValueError(
        "No detector survived negative selection. Increase nGrid or samplingMargin.",
      );
    }
    const keep = rng.permutation(tolerant).slice(0, nDetectors);
    this.detectors = candidates.selectRows(keep);
    this.affinityThresholds = Float64Array.from(keep, (index) => thresholds[index]!);
    this.detectorCount = keep.length;
  }

  protected score(Z: Matrix): Float64Array {
    const out = new Float64Array(Z.rows);
    const thresholds = this.affinityThresholds;
    for (let start = 0; start < Z.rows; start += 1024) {
      const affinity = this.affinity(Z.sliceRows(start, start + 1024), this.detectors);
      for (let i = 0; i < affinity.rows; i++) {
        let best = -Infinity;
        for (let j = 0; j < affinity.cols; j++) {
          const margin = affinity.data[i * affinity.cols + j]! - thresholds[j]!;
          if (margin > best) best = margin;
        }
        out[start + i] = best;
      }
    }
    return out;
  }
}
