/** Negative-selection-based self-adaptive classifier. */

import { concat } from "../core/array.js";
import { Matrix, type MatrixLike } from "../core/matrix.js";
import type { RandomState } from "../core/random.js";
import { sphereMargin, type SelfSpace } from "../space.js";
import { VDetector, type VDetectorParams } from "./v-detector.js";

/** Options of {@link NSSAC}. It adds none to those of {@link VDetector}. */
export type NSSACParams = VDetectorParams;

/**
 * Self-adaptive classifier with detectors that move and resize.
 *
 * Starts as a V-detector. Feedback through `partialFit` then changes the
 * detectors themselves: those that match new self samples shrink, or move
 * away if nothing is left, and confirmed non-self samples that no detector
 * matches get a new detector.
 *
 * `y` may be passed to `fit` as well, with 0 for self and 1 for known
 * non-self. Feedback can raise the number of detectors above `nDetectors`.
 *
 * The feature scaling and the self radius are frozen by the first `fit`, so
 * scores stay comparable over time. With `calibrationFolds`, the detectors
 * of every fold are kept and updated as well, so the fitted object holds
 * that many more copies of the detectors and of the self samples.
 *
 * Reference: S. N. S. Fakhari and A. M. E. Moghadam, "NSSAC: Negative
 * selection-based self adaptive classifier," INISTA, 2011.
 */
export class NSSAC extends VDetector {
  declare readonly params: Required<NSSACParams>;

  /** Detectors shrunk since `fit`. Set by `fit`. */
  declare nResized: number;
  /** Detectors moved since `fit`. Set by `fit`. */
  declare nMoved: number;
  /** Detectors added for known non-self samples since `fit`. Set by `fit`. */
  declare nAdded: number;

  override get usesLabels(): boolean {
    return true;
  }

  protected override get keepsFolds(): boolean {
    return true;
  }

  /**
   * Learn from new samples without starting over.
   *
   * `decisionScores`, `labels` and `threshold` are recomputed on all self
   * samples seen so far. With `calibrationFolds`, each fold's detectors
   * learn the new rows of the other folds, and every self sample is scored
   * by the detectors that have not seen it. Calling this before `fit` is
   * the same as calling `fit`.
   *
   * @param X New samples, one per row.
   * @param y 0 for self and 1 for confirmed non-self. `null` means all rows
   * are self.
   */
  partialFit(X: MatrixLike, y?: ArrayLike<number> | null): this {
    return this.partialFitOnline(X, y);
  }

  protected override fitDetectors(space: SelfSpace, rng: RandomState): void {
    this.nResized = 0;
    this.nMoved = 0;
    this.nAdded = 0;
    super.fitDetectors(space, rng);
    this.addNonself(space, this.nonselfSamples);
  }

  protected override update(space: SelfSpace, freshSelf: Matrix, freshNonself: Matrix): void {
    if (freshSelf.rows > 0) {
      let centers = this.detectors.copy();
      const n = centers.rows;
      const limit = space.clearance(centers);
      const lost = Uint8Array.from(limit, (value) => (value <= 0 ? 1 : 0));
      let radii: Float64Array = new Float64Array(n);
      for (let j = 0; j < n; j++) {
        if (this.detectorRadii[j]! > limit[j]! && !lost[j]) this.nResized += 1;
        radii[j] = Math.min(this.detectorRadii[j]!, limit[j]!);
      }
      for (let round = 0; round < 10; round++) {
        const stuck: number[] = [];
        for (let j = 0; j < n; j++) if (radii[j]! <= 0) stuck.push(j);
        if (stuck.length === 0) break;
        const step = 2 * space.selfRadius + 1e-6;
        const moved = centers.selectRows(stuck);
        const away = space.awayFromSelf(moved);
        for (let i = 0; i < moved.data.length; i++) moved.data[i]! += step * away.data[i]!;
        const clipped = space.clip(moved);
        const clearance = space.clearance(clipped);
        stuck.forEach((j, i) => {
          centers.setRow(j, clipped.row(i));
          radii[j] = clearance[i]!;
        });
      }
      const alive = Uint8Array.from(radii, (value) => (value > 0 ? 1 : 0));
      for (let j = 0; j < n; j++) if (lost[j] && alive[j]) this.nMoved += 1;
      if (alive.some((flag) => flag !== 0)) {
        centers = centers.filterRows(alive);
        radii = radii.filter((_, j) => alive[j]);
      }
      this.detectors = centers;
      this.detectorRadii = radii;
    }
    this.addNonself(space, freshNonself);
    this.detectorCount = this.detectors.rows;
  }

  /** Give every known non-self sample that no detector matches its own detector. */
  protected addNonself(space: SelfSpace, samples: Matrix): void {
    for (let i = 0; i < samples.rows; i++) {
      const point = samples.sliceRows(i, i + 1);
      if (sphereMargin(point, this.detectors, this.detectorRadii)[0]! > 0) continue;
      const gap = space.nearestDistance(point)[0]!;
      // Contradicts a self sample; keep self tolerance.
      if (gap <= 1e-9) continue;
      // Inside a self ball the detector may only fill half the gap.
      const radius = Math.max(gap - space.selfRadius, gap / 2);
      this.detectors = Matrix.vstack([this.detectors, point]);
      this.detectorRadii = concat(this.detectorRadii, [radius]);
      this.nAdded += 1;
    }
    this.detectorCount = this.detectors.rows;
  }
}
