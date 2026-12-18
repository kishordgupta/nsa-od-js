/** Interface detector with online adaptive learning. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { concat, distancesTo } from "../core/array.js";
import { Matrix, type MatrixLike } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { greedyCover, sphereMargin, type SelfSpace } from "../space.js";

/** Options of {@link OALIDetector}. */
export interface OALIDetectorParams extends NSAParams {
  /**
   * Spacing of the kept balls relative to the self radius, in (0, 1]. Lower
   * values keep more balls and follow the data more closely.
   *
   * @defaultValue 0.5
   */
  resolution?: number;
}

/**
 * Interface detector (I-detector) with online adaptive learning.
 *
 * Instead of filling non-self space, the model keeps the interface between
 * self and non-self: a compact set of self balls whose outer surface
 * separates the two. This leaves no holes. `partialFit` adds a ball only
 * for new self samples outside the interface, and drops balls refuted by
 * confirmed non-self samples.
 *
 * The decision is a thresholded distance to a condensed self set, so it is
 * close to a nearest-neighbour detector.
 *
 * `randomState` is accepted for a uniform interface; the result is
 * deterministic.
 *
 * With `calibrationFolds`, the detectors of every fold are kept and updated
 * as well, so the fitted object holds that many more copies of the
 * detectors and of the self samples.
 *
 * Reference: D. Li, S. Liu and H. Zhang, "A negative selection algorithm
 * with online adaptive learning under small samples for anomaly detection,"
 * Neurocomputing, 2015.
 */
export class OALIDetector extends BaseNSA {
  declare readonly params: Required<OALIDetectorParams>;

  /** Centers of the interface balls, one per row. Set by `fit`. */
  declare detectors: Matrix;
  /** Their radii. Set by `fit`. */
  declare detectorRadii: Float64Array;
  /** Number of interface balls. Set by `fit`. */
  declare detectorCount: number;

  constructor(params: OALIDetectorParams = {}) {
    super(withDefaults({ resolution: 0.5 }, params));
  }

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

  protected fitDetectors(space: SelfSpace, _rng: RandomState): void {
    this.detectors = Matrix.empty(space.nFeatures);
    this.detectorRadii = new Float64Array(0);
    this.update(space, space.samples, this.nonselfSamples);
  }

  protected override update(space: SelfSpace, freshSelf: Matrix, _freshNonself: Matrix): void {
    const spacing = this.params.resolution * space.selfRadius;
    if (freshSelf.rows > 0) {
      const known = sphereMargin(
        freshSelf,
        this.detectors,
        new Float64Array(this.detectors.rows).fill(spacing),
      );
      freshSelf = freshSelf.filterRows(Array.from(known, (value) => value < 0));
    }
    if (freshSelf.rows > 0) {
      freshSelf = freshSelf.selectRows(greedyCover(freshSelf, spacing));
      this.detectors = Matrix.vstack([this.detectors, freshSelf]);
      this.detectorRadii = concat(
        this.detectorRadii,
        new Float64Array(freshSelf.rows).fill(space.selfRadius),
      );
    }
    if (this.nonselfSamples.rows > 0) {
      // Shrink balls that contain confirmed non-self samples.
      this.detectorRadii = this.detectorRadii.map((radius, j) => {
        const gap = distancesTo(this.nonselfSamples, this.detectors.row(j));
        let limit = Infinity;
        for (let i = 0; i < gap.length; i++) if (gap[i]! < limit) limit = gap[i]!;
        return Math.min(radius, 0.99 * limit);
      });
    }
    this.detectorCount = this.detectors.rows;
  }

  protected score(Z: Matrix): Float64Array {
    return sphereMargin(Z, this.detectors, this.detectorRadii).map((value) => -value);
  }
}
