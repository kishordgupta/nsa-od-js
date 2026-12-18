/** Template classes shared by every negative selection detector. */

import { range } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix, checkArray, type MatrixLike } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import {
  checkRandomState,
  RandomState,
  type RandomSeed,
  type RandomStateSnapshot,
} from "../core/random.js";
import { applyMinMax, fitMinMax, type MinMaxScaler } from "../core/scaler.js";
import { warn } from "../core/warnings.js";
import { SelfSpace, selectUncovered, sphereMargin } from "../space.js";
import { BaseDetector, type DetectorParams } from "./detector.js";

const POSITIVE_INT = new Set([
  "nDetectors",
  "maxCandidates",
  "nGrid",
  "nBits",
  "nClusters",
  "nEstimators",
  "nLevels",
  "nComponents",
  "leafSize",
  "maxIter",
  "maxAge",
  "optimizationIter",
  "populationSize",
  "nGroups",
  "ruleSize",
  "nPermutations",
  "chunkSize",
  "nFlies",
  "nClones",
  "growthSteps",
  "batchSize",
]);
const POSITIVE_REAL = new Set(["radius", "cellSize"]);
const NONNEGATIVE_REAL = new Set(["selfRadius", "samplingMargin"]);
const UNIT_REAL = new Set([
  "featureSubsample",
  "costimulation",
  "maxOverlap",
  "targetCoverage",
  "outlierFraction",
  "tolerance",
  "subsample",
  "resolution",
]);

/** Options shared by all negative selection detectors. */
export interface NSAParams extends DetectorParams {
  /**
   * Radius around each self sample, in [0, 1]-scaled space, that detectors
   * may not enter. `null` estimates it from the data.
   *
   * @defaultValue null
   */
  selfRadius?: number | null;
  /**
   * Expansion of the scaled training bounds on each side. Points beyond it
   * are always scored as non-self.
   *
   * @defaultValue 0.5
   */
  samplingMargin?: number;
  /**
   * Seed for reproducible detector generation: an integer, a
   * {@link RandomState} to share, or `null` for a random seed.
   *
   * @defaultValue null
   */
  randomState?: RandomSeed;
  /**
   * Number of folds used to set `threshold`. Each training row is scored by
   * detectors generated without its fold, so that `predict` flags about
   * `contamination` of new normal samples. The detectors are generated once
   * more for every fold. `null` scores the training rows with the final
   * detectors: this is faster, but those rows score lower than new data, so
   * `predict` flags more than `contamination`.
   *
   * @defaultValue 5
   */
  calibrationFolds?: number | null;
}

/**
 * Template for detectors trained on self samples in a scaled box.
 *
 * Subclasses implement {@link BaseNSA.fitDetectors} and
 * {@link BaseNSA.score}. The template validates input, scales features to
 * [0, 1], generates the detectors, and sets the threshold.
 *
 * Every row passed to `fit` is treated as self (normal), unless the
 * subclass is semi-supervised and `y` marks the row with 1.
 *
 * Scores are signed matching margins: a positive score means the sample is
 * recognised as non-self. Points outside the bounded feature box are
 * non-self by definition. A score never depends on the rest of the batch.
 *
 * The detectors and the scores of new data do not depend on
 * `calibrationFolds`. It changes only `decisionScores`, `threshold`,
 * `labels` and what is derived from them.
 */
export abstract class BaseNSA extends BaseDetector {
  declare readonly params: Required<NSAParams>;

  /** Number of features seen by `fit`. */
  declare nFeaturesIn: number;
  /** Scaling of the features to [0, 1], fitted on the self samples. */
  declare scaler: MinMaxScaler;
  /** Columns of the scaled data that the detectors use. */
  declare featureIndices: Int32Array;
  /** Scaled rows that `y` marked as non-self. */
  declare nonselfSamples: Matrix;
  /** Scaled self samples, self radius and bounds. */
  declare space: SelfSpace;
  /** Fold of each self sample, when the fold detectors are kept. */
  declare protected foldIndex: Int32Array;
  /** Detectors of each fold, when they are kept to keep learning online. */
  declare protected foldTwins: this[];

  constructor(params: NSAParams = {}) {
    super(
      withDefaults(
        { selfRadius: null, samplingMargin: 0.5, randomState: null, calibrationFolds: 5 },
        params,
      ),
    );
  }

  // -- to implement -------------------------------------------------------

  /** Generate detectors and store them as fitted properties of `this`. */
  protected abstract fitDetectors(space: SelfSpace, rng: RandomState): void;

  /** Score scaled points `Z`; positive means non-self. */
  protected abstract score(Z: Matrix): Float64Array;

  /** Whether `fit` treats rows with `y == 1` as known non-self. */
  get usesLabels(): boolean {
    return false;
  }

  /** Whether the detectors of each fold are kept, to keep learning online. */
  protected get keepsFolds(): boolean {
    return false;
  }

  /**
   * Learn from new samples. Only online detectors implement it; they call
   * it from {@link BaseNSA.partialFitOnline}.
   */
  protected update(_space: SelfSpace, _freshSelf: Matrix, _freshNonself: Matrix): void {
    throw new Error(`${this.constructor.name} does not learn online`);
  }

  // -- public API ---------------------------------------------------------

  /**
   * Generate detectors that tolerate the given self samples.
   *
   * @param X Training samples, one per row, assumed to be representative
   * normal data.
   * @param y Ignored unless the detector is documented as semi-supervised,
   * in which case 0 marks self and 1 marks known non-self.
   */
  fit(X: MatrixLike, y?: ArrayLike<number> | null): this {
    this.reset();
    this.checkParams();
    const data = checkArray(X);
    this.nFeaturesIn = data.cols;
    const rng = checkRandomState(this.params.randomState);
    const start = rng.getState();

    const nonself = this.nonselfMask(data, y);
    const isSelf = nonself.map((flag) => (flag ? 0 : 1));
    this.scaler = fitMinMax(data.filterRows(isSelf));
    let Z = applyMinMax(this.scaler, data);
    this.featureIndices = this.selectFeatures(Z, nonself);
    Z = Z.selectColumns(this.featureIndices);
    this.nonselfSamples = Z.filterRows(nonself);
    this.space = new SelfSpace(
      Z.filterRows(isSelf),
      this.params.selfRadius,
      this.params.samplingMargin,
    );
    try {
      this.fitDetectors(this.space, rng);
    } catch (error) {
      this.reset();
      throw error;
    }
    this.calibrate(Z, this.heldOutScores(Z, nonself, rng, start));
    return this;
  }

  /**
   * Anomaly scores; higher is more abnormal.
   *
   * Scores are signed margins in scaled feature space. They are positive
   * for samples recognised as non-self.
   */
  decisionFunction(X: MatrixLike): Float64Array {
    return this.fullScore(this.transform(X));
  }

  /**
   * True where a detector recognises the sample as non-self.
   *
   * This is the native negative-selection decision (score > 0). It does not
   * use `contamination` or `threshold`, unlike `predict`.
   */
  isNonself(X: MatrixLike): boolean[] {
    return Array.from(this.decisionFunction(X), (value) => value > 0);
  }

  /**
   * Scores of points that are already scaled and inside the box. Used by
   * `estimateCoverage`; most code should call `decisionFunction`.
   */
  scoreScaled(Z: Matrix): Float64Array {
    return this.score(Z);
  }

  // -- internals ----------------------------------------------------------

  /** Set the threshold from `heldOut` scores, or from those of `Z`. */
  protected calibrate(Z: Matrix, heldOut: Float64Array | null = null): void {
    this.decisionScores = heldOut === null ? this.fullScore(Z) : heldOut;
    this.processDecisionScores();
  }

  /**
   * Score each training row with detectors generated without it.
   *
   * The rows are split into folds. For each fold the detectors are
   * generated again from the other rows, with the random draws, self radius
   * and box of the final fit, so that only the missing rows differ. Returns
   * `null` when the training scores must be used.
   */
  protected heldOutScores(
    Z: Matrix,
    nonself: Uint8Array,
    rng: RandomState,
    start: RandomStateSnapshot,
  ): Float64Array | null {
    const selfRows = range(Z.rows).filter((i) => !nonself[i]);
    const nonselfRows = range(Z.rows).filter((i) => nonself[i]);
    const nFolds = Math.min(this.params.calibrationFolds ?? 0, selfRows.length);
    if (nFolds < 2) return null;
    const fold = new Int32Array(Z.rows);
    for (const rows of [selfRows, nonselfRows]) {
      const order = rng.permutation(rows);
      for (let i = 0; i < order.length; i++) fold[order[i]!] = i % nFolds;
    }
    const scores = new Float64Array(Z.rows);
    const twins: this[] = [];
    for (let index = 0; index < nFolds; index++) {
      const keepSelf = Array.from(selfRows, (row) => fold[row] !== index);
      const keepNonself = Array.from(nonselfRows, (row) => fold[row] !== index);
      const twin = this.twin(
        this.space.subset(keepSelf),
        Z.selectRows(nonselfRows).filterRows(keepNonself),
      );
      const replay = new RandomState(0).setState(start);
      try {
        twin.fitDetectors(twin.space, replay);
      } catch (error) {
        if (!(error instanceof ValueError)) throw error;
        warn(
          "threshold is set on the training scores, because the detectors " +
            `could not be generated for a fold: ${error.message}`,
        );
        return null;
      }
      const held = range(Z.rows).filter((row) => fold[row] === index);
      const heldScores = twin.fullScore(Z.selectRows(held));
      for (let i = 0; i < held.length; i++) scores[held[i]!] = heldScores[i]!;
      twins.push(twin);
    }
    if (this.keepsFolds) {
      this.foldIndex = Int32Array.from(selfRows, (row) => fold[row]!);
      this.foldTwins = twins;
    }
    return scores;
  }

  /** An unfitted copy that shares this detector's scaling. */
  protected twin(space: SelfSpace, nonselfSamples: Matrix): this {
    const twin = this.clone();
    twin.nFeaturesIn = this.nFeaturesIn;
    twin.scaler = this.scaler;
    twin.featureIndices = this.featureIndices;
    twin.space = space;
    twin.nonselfSamples = nonselfSamples;
    return twin;
  }

  /** Scores of scaled points, with points beyond the box always non-self. */
  protected fullScore(Z: Matrix): Float64Array {
    const outside = this.space.outside(Z);
    const score = Float64Array.from(this.score(Z));
    for (let i = 0; i < score.length; i++) {
      if (outside[i]! > 0) score[i] = Math.max(score[i]!, outside[i]!);
    }
    return score;
  }

  /** Validate, scale and select the features of new rows. */
  protected transform(X: MatrixLike): Matrix {
    this.checkFitted();
    const data = checkArray(X);
    if (data.cols !== this.nFeaturesIn) {
      throw new ValueError(
        `X has ${data.cols} features, but ${this.constructor.name} is expecting ` +
          `${this.nFeaturesIn} features as input`,
      );
    }
    return applyMinMax(this.scaler, data).selectColumns(this.featureIndices);
  }

  /** 1 for each row that `y` marks as known non-self. */
  protected nonselfMask(X: Matrix, y?: ArrayLike<number> | null): Uint8Array {
    const mask = new Uint8Array(X.rows);
    if (!this.usesLabels || y === undefined || y === null) return mask;
    if (y.length !== X.rows) {
      throw new ValueError(`X and y have inconsistent lengths: ${X.rows}, ${y.length}`);
    }
    let selfCount = 0;
    for (let i = 0; i < y.length; i++) {
      const label = Number(y[i]);
      if (label !== 0 && label !== 1) {
        throw new ValueError("y must contain only 0 (self) and 1 (non-self)");
      }
      mask[i] = label;
      if (label === 0) selfCount++;
    }
    if (selfCount === 0) throw new ValueError("y must mark at least one self sample (0)");
    return mask;
  }

  /** Columns of the scaled training data that the detectors will use. */
  protected selectFeatures(Z: Matrix, _nonself: Uint8Array): Int32Array {
    return range(Z.cols);
  }

  /** Forget everything learned by `fit`. */
  protected reset(): void {
    for (const key of Object.keys(this)) {
      if (key !== "params") delete (this as Record<string, unknown>)[key];
    }
  }

  /** Throw {@link ValueError} when an option has an invalid value. */
  protected checkParams(): void {
    this.checkContamination();
    const folds = this.params.calibrationFolds;
    if (folds !== null && (typeof folds !== "number" || !Number.isInteger(folds) || folds < 2)) {
      throw new ValueError(
        `calibrationFolds must be null or an integer of at least 2, got: ${String(folds)}`,
      );
    }
    for (const [name, value] of Object.entries(this.params)) {
      if (value === null || value === undefined) continue;
      const number = typeof value === "number";
      let ok: boolean;
      let rule: string;
      if (POSITIVE_INT.has(name)) {
        ok = number && Number.isInteger(value) && value >= 1;
        rule = "a positive integer";
      } else if (POSITIVE_REAL.has(name)) {
        ok = number && Number.isFinite(value) && value > 0;
        rule = "a positive number";
      } else if (NONNEGATIVE_REAL.has(name)) {
        ok = number && Number.isFinite(value) && value >= 0;
        rule = "a non-negative number";
      } else if (UNIT_REAL.has(name)) {
        ok = number && value > 0 && value <= 1;
        rule = "in (0, 1]";
      } else {
        continue;
      }
      if (!ok) throw new ValueError(`${name} must be ${rule}, got: ${String(value)}`);
    }
  }

  // -- online learning ----------------------------------------------------

  /**
   * Shared implementation of `partialFit` for online detectors.
   *
   * The feature scaling and the self radius are frozen by the first `fit`,
   * so scores stay comparable over time. `decisionScores`, `labels` and
   * `threshold` are recomputed on all self samples seen so far. With
   * `calibrationFolds`, each fold's detectors learn the new rows of the
   * other folds, and every self sample is scored by the detectors that have
   * not seen it.
   */
  protected partialFitOnline(X: MatrixLike, y?: ArrayLike<number> | null): this {
    if (this.space === undefined) return this.fit(X, y);
    const Z = this.transform(X);
    const mask = new Uint8Array(Z.rows);
    if (y !== undefined && y !== null) {
      let valid = y.length === Z.rows;
      for (let i = 0; valid && i < y.length; i++) {
        const label = Number(y[i]);
        valid = label === 0 || label === 1;
        mask[i] = label;
      }
      if (!valid) throw new ValueError("y must contain one 0 or 1 per row of X");
    }
    const freshSelf = Z.filterRows(mask.map((flag) => (flag ? 0 : 1)));
    const freshNonself = Z.filterRows(mask);
    if (freshSelf.rows > 0) {
      this.space = new SelfSpace(
        Matrix.vstack([this.space.samples, freshSelf]),
        this.space.selfRadius,
        this.params.samplingMargin,
      );
    }
    this.nonselfSamples = Matrix.vstack([this.nonselfSamples, freshNonself]);
    this.update(this.space, freshSelf, freshNonself);
    this.calibrate(this.space.samples, this.updateFolds(freshSelf, freshNonself));
    return this;
  }

  /**
   * Teach each fold the new rows of the others, and score the rest.
   *
   * Returns the held-out score of every self sample, or `null` when no fold
   * detectors were kept by `fit`.
   */
  protected updateFolds(freshSelf: Matrix, freshNonself: Matrix): Float64Array | null {
    const twins = this.foldTwins;
    if (twins === undefined || this.params.calibrationFolds === null) {
      // Folds that miss an update can never be used again.
      delete (this as Record<string, unknown>).foldTwins;
      delete (this as Record<string, unknown>).foldIndex;
      return null;
    }
    const known = this.foldIndex.length;
    const freshFold = Int32Array.from(
      { length: freshSelf.rows },
      (_, i) => (known + i) % twins.length,
    );
    const fold = new Int32Array(known + freshFold.length);
    fold.set(this.foldIndex);
    fold.set(freshFold, known);
    this.foldIndex = fold;
    const samples = this.space.samples;
    const scores = new Float64Array(samples.rows);
    twins.forEach((twin, index) => {
      const held = range(samples.rows).filter((row) => fold[row] === index);
      twin.space = this.space.subset(Array.from(fold, (value) => value !== index));
      twin.nonselfSamples = Matrix.vstack([twin.nonselfSamples, freshNonself]);
      twin.update(
        twin.space,
        freshSelf.filterRows(Array.from(freshFold, (value) => value !== index)),
        freshNonself,
      );
      const heldScores = twin.fullScore(samples.selectRows(held));
      for (let i = 0; i < held.length; i++) scores[held[i]!] = heldScores[i]!;
    });
    return scores;
  }
}

/** Options shared by detectors made of hyperspheres. */
export interface SphereParams extends NSAParams {
  /**
   * Maximum number of detectors to keep.
   *
   * @defaultValue 128
   */
  nDetectors?: number;
  /**
   * Budget of candidate detectors. `null` uses
   * `max(2000, 20 * nDetectors)`.
   *
   * @defaultValue null
   */
  maxCandidates?: number | null;
}

/** Centers and radii of a set of spherical detectors. */
export interface Spheres {
  centers: Matrix;
  radii: Float64Array;
}

/**
 * Template for detectors whose non-self detectors are hyperspheres.
 *
 * Subclasses implement {@link BaseSphereNSA.generate} and return centers
 * and radii. The score is `max_j(radius_j - distance(x, center_j))`.
 */
export abstract class BaseSphereNSA extends BaseNSA {
  declare readonly params: Required<SphereParams>;

  /** Detector centers in scaled space, one per row. Set by `fit`. */
  declare detectors: Matrix;
  /** Detector radii. Set by `fit`. */
  declare detectorRadii: Float64Array;
  /** Number of detectors kept. Set by `fit`. */
  declare detectorCount: number;

  constructor(params: SphereParams = {}) {
    super(withDefaults({ nDetectors: 128, maxCandidates: null }, params));
  }

  /** Return the centers and radii of the mature detectors. */
  protected abstract generate(space: SelfSpace, rng: RandomState): Spheres;

  protected fitDetectors(space: SelfSpace, rng: RandomState): void {
    const { centers, radii } = this.generate(space, rng);
    this.setDetectors(centers, radii);
  }

  protected setDetectors(centers: Matrix, radii: ArrayLike<number>): void {
    if (centers.rows === 0) {
      throw new ValueError(
        "No detector survived negative selection. Reduce selfRadius (or radius), " +
          "or increase samplingMargin or maxCandidates.",
      );
    }
    this.detectors = centers;
    this.detectorRadii = Float64Array.from(radii);
    this.detectorCount = centers.rows;
  }

  protected score(Z: Matrix): Float64Array {
    return sphereMargin(Z, this.detectors, this.detectorRadii);
  }

  /** Number of candidate detectors that may be tried. */
  protected get budget(): number {
    return this.params.maxCandidates || Math.max(2000, 20 * this.params.nDetectors);
  }

  /** Keep tolerant candidates, in order, that add new coverage. */
  protected mature(space: SelfSpace, centers: Matrix, radii?: Float64Array): Spheres {
    const size = radii ?? space.clearance(centers);
    const keep = selectUncovered(centers, size, this.params.nDetectors);
    return { centers: centers.selectRows(keep), radii: Float64Array.from(keep, (i) => size[i]!) };
  }
}
