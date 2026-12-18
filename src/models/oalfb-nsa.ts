/** Boundary-fixed NSA with online adaptive learning. */

import { argsort, concat } from "../core/array.js";
import { Matrix, type MatrixLike } from "../core/matrix.js";
import type { RandomState } from "../core/random.js";
import { sorted } from "../core/stats.js";
import type { SelfSpace } from "../space.js";
import { FBNSA, type FBNSAParams } from "./fb-nsa.js";

const MAX_CLAIMED = 5000;

/** Options of {@link OALFBNSA}; the same as those of {@link FBNSA}. */
export type OALFBNSAParams = FBNSAParams;

/** Median, like `numpy.median`: the mean of the two middle values. */
function median(values: ArrayLike<number>): number {
  const ordered = sorted(values);
  const middle = ordered.length >> 1;
  return ordered.length % 2 === 1
    ? ordered[middle]!
    : (ordered[middle - 1]! + ordered[middle]!) / 2;
}

/**
 * Boundary-fixed NSA that keeps adapting under small samples.
 *
 * `partialFit` extends the self region with the cells of new self samples
 * and rebuilds the detector layer around it. Confirmed non-self samples
 * carve their cells back out, unless a self sample shares the cell.
 *
 * See {@link FBNSA} for the options.
 *
 * With few samples the cells may not join up, so self samples also claim
 * the cells their self ball reaches along every axis. Those claimed cells
 * are the ones non-self feedback can take back. On large or wide data only
 * the most isolated samples claim extra cells, which bounds the cost.
 *
 * With `calibrationFolds`, the detectors of every fold are kept and updated
 * as well, so the fitted object holds that many more copies of the
 * detectors and of the self samples.
 *
 * Reference: D. Li, S. Liu and H. Zhang, "A boundary-fixed negative
 * selection algorithm with online adaptive learning under small samples for
 * anomaly detection," Engineering Applications of Artificial Intelligence,
 * 2016.
 */
export class OALFBNSA extends FBNSA {
  declare readonly params: Required<OALFBNSAParams>;

  override get usesLabels(): boolean {
    return true;
  }

  protected override get keepsFolds(): boolean {
    return true;
  }

  /**
   * Learn from new samples without starting over.
   *
   * The feature scaling and the self radius are frozen by the first `fit`,
   * so scores stay comparable over time. `decisionScores`, `labels` and
   * `threshold` are recomputed on all self samples seen so far. With
   * `calibrationFolds`, each fold's detectors learn the new rows of the
   * other folds, and every self sample is scored by the detectors that have
   * not seen it. Calling this before `fit` is the same as calling `fit`.
   *
   * @param X New samples, one per row.
   * @param y 0 for self and 1 for confirmed non-self. `null` means all rows
   * are self.
   */
  partialFit(X: MatrixLike, y?: ArrayLike<number> | null): this {
    return this.partialFitOnline(X, y);
  }

  protected override fitDetectors(space: SelfSpace, rng: RandomState): void {
    super.fitDetectors(space, rng);
    this.relearn(space);
  }

  /** Rebuild the self cells from the samples and the cells they claim. */
  protected relearn(space: SelfSpace): void {
    const samples = space.samples;
    const d = space.nFeatures;
    const limit = Math.max(1, Math.floor(MAX_CLAIMED / (2 * d)));
    const sparse = argsort(space.neighborDistance(1), true);
    const isolated = samples.selectRows(sparse.subarray(0, limit));
    let halo = new Matrix(2 * d * isolated.rows, d);
    let next = 0;
    for (let j = 0; j < d; j++) {
      for (const sign of [-1, 1]) {
        for (let i = 0; i < isolated.rows; i++) {
          const row = halo.row(next++);
          row.set(isolated.row(i));
          row[j]! += sign * space.selfRadius;
        }
      }
    }
    if (this.nonselfSamples.rows > 0) {
      const refuted = new Set<string>();
      const cells = this.cells(this.nonselfSamples);
      for (let i = 0; i < cells.rows; i++) refuted.add(cells.row(i).join(","));
      const claimed = this.cells(halo);
      halo = halo.filterRows(
        Array.from({ length: halo.rows }, (_, i) => !refuted.has(claimed.row(i).join(","))),
      );
    }
    this.learnCells(Matrix.vstack([samples, halo]));
  }

  protected override update(space: SelfSpace, _freshSelf: Matrix, _freshNonself: Matrix): void {
    this.extendEdges(space);
    this.relearn(space);
  }

  /** Add cells where new self samples enlarged the box. */
  protected extendEdges(space: SelfSpace): void {
    this.edges = this.edges.map((edges, j) => {
      const gaps = new Float64Array(edges.length - 1);
      for (let i = 0; i < gaps.length; i++) gaps[i] = edges[i + 1]! - edges[i]!;
      const width = median(gaps);
      const first = edges[0]!;
      const last = edges[edges.length - 1]!;
      const below = Math.trunc(Math.ceil(Math.max(first - space.low[j]!, 0) / width));
      const above = Math.trunc(Math.ceil(Math.max(space.high[j]! - last, 0) / width));
      return concat(
        Float64Array.from({ length: below }, (_, i) => first - width * (below - i)),
        edges,
        Float64Array.from({ length: above }, (_, i) => last + width * (i + 1)),
      );
    });
  }
}
