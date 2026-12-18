import { NotFittedError, ValueError } from "../core/errors.js";
import { Matrix, type MatrixLike } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import { binomCdf, erf, mean, percentile, searchSorted, sorted, std } from "../core/stats.js";
import { encodeModel, type SavedModel } from "../serialize.js";

/**
 * Object that labels training scores itself, in place of a contamination
 * rate. `eval` returns 1 for outliers and 0 for inliers, like the
 * thresholders of the Python package PyThresh.
 */
export interface Thresholder {
  eval(scores: Float64Array): ArrayLike<number>;
}

/** Options shared by all detectors. */
export interface DetectorParams {
  /**
   * Share of samples that `predict` should flag, in (0, 0.5]. It places
   * `threshold`. A {@link Thresholder} is also accepted.
   *
   * @defaultValue 0.1
   */
  contamination?: number | Thresholder;
}

/**
 * Base class of all outlier detectors in this package.
 *
 * The public surface has the same meaning as in PyOD's `BaseDetector` and
 * scikit-learn's outlier detectors, with JavaScript naming:
 * `decisionScores`, `threshold`, `labels`, `decisionFunction`, `predict`,
 * `predictProba` and `predictConfidence`.
 */
export abstract class BaseDetector {
  /** Options of the detector, with defaults filled in. */
  readonly params: Required<DetectorParams>;

  /**
   * Scores of the training rows; higher is more abnormal. Set by `fit`.
   */
  declare decisionScores: Float64Array;
  /** Score above which a sample is labelled an outlier. Set by `fit`. */
  declare threshold: number;
  /** Training labels: 0 for inliers, 1 for outliers. Set by `fit`. */
  declare labels: Uint8Array;
  /** Mean of the training scores. */
  declare protected scoreMean: number;
  /** Standard deviation of the training scores. */
  declare protected scoreStd: number;

  constructor(params: DetectorParams = {}) {
    this.params = withDefaults({ contamination: 0.1 }, params) as Required<DetectorParams>;
  }

  /** Fit the detector and return it. */
  abstract fit(X: MatrixLike, y?: ArrayLike<number> | null): this;

  /** Raw anomaly scores of `X`; higher is more abnormal. */
  abstract decisionFunction(X: MatrixLike): Float64Array;

  /** Whether `fit` has been called. */
  get isFitted(): boolean {
    return (
      this.decisionScores !== undefined && this.threshold !== undefined && this.labels !== undefined
    );
  }

  /** Copy of the options of the detector. */
  getParams(): this["params"] {
    return { ...this.params };
  }

  /** Change options. They take effect at the next `fit`. */
  setParams(params: Partial<this["params"]>): this {
    for (const key of Object.keys(params)) {
      if (!(key in this.params)) {
        throw new ValueError(
          `Invalid parameter ${JSON.stringify(key)}. Valid parameters are: ` +
            Object.keys(this.params).join(", "),
        );
      }
    }
    Object.assign(this.params, params);
    return this;
  }

  /** A new, unfitted detector with the same options. */
  clone(): this {
    const Class = this.constructor as new (params: object) => this;
    return new Class({ ...this.params });
  }

  /** Binary labels, where 1 marks an outlier. */
  predict(X: MatrixLike): Uint8Array {
    this.checkFitted();
    return this.applyThreshold(this.decisionFunction(X));
  }

  /**
   * Probabilities of being an inlier (column 0) and an outlier (column 1).
   *
   * `"linear"` rescales scores by the training range; `"unify"` uses the
   * Gaussian scaling of Kriegel et al. (2011).
   */
  predictProba(X: MatrixLike, method: "linear" | "unify" = "linear"): Matrix {
    this.checkFitted();
    if (method !== "linear" && method !== "unify") {
      throw new ValueError(`method must be 'linear' or 'unify', got ${JSON.stringify(method)}`);
    }
    const scores = this.decisionFunction(X);
    const out = new Matrix(scores.length, 2);
    let low = Infinity;
    let high = -Infinity;
    for (const value of this.decisionScores) {
      if (value < low) low = value;
      if (value > high) high = value;
    }
    const span = high - low > 0 ? high - low : 1;
    const sigma = this.scoreStd > 0 ? this.scoreStd : Number.EPSILON;
    for (let i = 0; i < scores.length; i++) {
      let outlier =
        method === "linear"
          ? (scores[i]! - low) / span
          : erf((scores[i]! - this.scoreMean) / (sigma * Math.SQRT2));
      outlier = Math.min(Math.max(outlier, 0), 1);
      out.set(i, 0, 1 - outlier);
      out.set(i, 1, outlier);
    }
    return out;
  }

  /**
   * How stable each prediction is under resampling of the training data, in
   * [0, 1]. Implements the Bayesian estimate of Perini et al. (2020).
   */
  predictConfidence(X: MatrixLike): Float64Array {
    this.checkFitted();
    const scores = this.decisionFunction(X);
    const n = this.decisionScores.length;
    const order = sorted(this.decisionScores);
    const rate =
      typeof this.params.contamination === "number" ? this.params.contamination : mean(this.labels);
    const labels = this.applyThreshold(scores);
    const out = new Float64Array(scores.length);
    for (let i = 0; i < scores.length; i++) {
      const rank = searchSorted(order, scores[i]!, "right");
      const posterior = (1 + rank) / (2 + n);
      const confidence = 1 - binomCdf(n - Math.trunc(n * rate), n, posterior);
      out[i] = labels[i] === 0 ? 1 - confidence : confidence;
    }
    return out;
  }

  /** Fit the detector and return the training labels. */
  fitPredict(X: MatrixLike, y?: ArrayLike<number> | null): Uint8Array {
    return this.fit(X, y).labels;
  }

  /**
   * The fitted detector as plain data that `JSON.stringify` accepts.
   * Restore it with `loadModel`.
   */
  toJSON(): SavedModel {
    return encodeModel(this);
  }

  /** Throw {@link NotFittedError} unless `fit` has been called. */
  protected checkFitted(): void {
    if (!this.isFitted) {
      throw new NotFittedError(
        `This ${this.constructor.name} instance is not fitted yet. Call 'fit' first.`,
      );
    }
  }

  protected checkContamination(): void {
    const value = this.params.contamination;
    if (value !== null && typeof value === "object" && typeof value.eval === "function") return;
    if (typeof value !== "number" || !(value > 0 && value <= 0.5)) {
      throw new ValueError(`contamination must be in (0, 0.5], got: ${String(value)}`);
    }
  }

  protected applyThreshold(scores: ArrayLike<number>): Uint8Array {
    const out = new Uint8Array(scores.length);
    for (let i = 0; i < scores.length; i++) out[i] = scores[i]! > this.threshold ? 1 : 0;
    return out;
  }

  /** Derive `threshold` and `labels` from `decisionScores`. */
  protected processDecisionScores(): void {
    const scores = this.decisionScores;
    const contamination = this.params.contamination;
    if (typeof contamination === "number") {
      this.threshold = percentile(scores, 100 * (1 - contamination));
      this.labels = this.applyThreshold(scores);
    } else {
      this.labels = Uint8Array.from(contamination.eval(scores), (value) => (value ? 1 : 0));
      // Thresholders may rescale scores internally, so recover the cut on
      // the raw scale from the labels they returned.
      let top = -Infinity;
      let low = Infinity;
      for (let i = 0; i < scores.length; i++) {
        if (this.labels[i] === 0 && scores[i]! > top) top = scores[i]!;
        if (scores[i]! < low) low = scores[i]!;
      }
      this.threshold =
        top > -Infinity ? top : low - Math.abs(low) * Number.EPSILON - Number.MIN_VALUE;
    }
    this.scoreMean = mean(scores);
    this.scoreStd = std(scores);
  }
}
