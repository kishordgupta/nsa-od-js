/** Gaussian mixture model, in the manner of scikit-learn's `GaussianMixture`. */

import { ValueError } from "../core/errors.js";
import { cholesky } from "../core/linalg.js";
import { Matrix } from "../core/matrix.js";
import type { RandomState } from "../core/random.js";
import { kmeans } from "./kmeans.js";

/** Shape of the covariance of every component. */
export type CovarianceType = "full" | "diag";

/** Options of {@link gaussianMixture}. */
export interface GaussianMixtureOptions {
  /**
   * `"full"` gives every component its own covariance matrix; `"diag"`
   * gives it one variance per feature.
   *
   * @defaultValue "full"
   */
  covarianceType?: CovarianceType;
  /** Value added to the variances, which keeps them positive. @defaultValue 1e-6 */
  regCovar?: number;
  /** Largest number of EM iterations. @defaultValue 100 */
  maxIter?: number;
  /**
   * EM stops when the mean log-likelihood changes by less than this.
   *
   * @defaultValue 1e-3
   */
  tol?: number;
}

interface MixtureBase {
  /** Weight of each component; the weights sum to 1. */
  weights: Float64Array;
  /** Mean of each component, one per row. */
  means: Matrix;
  /** Whether EM reached the tolerance before `maxIter`. */
  converged: boolean;
  /** Number of EM iterations done. */
  nIter: number;
  /** Mean log-likelihood of the training rows at the last E-step. */
  lowerBound: number;
}

/** A mixture whose components have full covariance matrices. */
export interface FullGaussianMixture extends MixtureBase {
  covarianceType: "full";
  /** One `d` × `d` covariance matrix per component. */
  covariances: Matrix[];
}

/** A mixture whose components have diagonal covariance matrices. */
export interface DiagGaussianMixture extends MixtureBase {
  covarianceType: "diag";
  /** Variances of each component, one row per component. */
  covariances: Matrix;
}

/**
 * A fitted Gaussian mixture. It is plain data, so a detector can keep it as
 * fitted state.
 */
export type GaussianMixture = FullGaussianMixture | DiagGaussianMixture;

const LOG_2PI = Math.log(2 * Math.PI);

/**
 * `log(weight_k) + log N(x_i | mean_k, covariance_k)` for every row `i` of
 * `X` and component `k`.
 */
function weightedLogProb(model: GaussianMixture, X: Matrix): Matrix {
  const n = X.rows;
  const d = X.cols;
  const k = model.means.rows;
  const out = new Matrix(n, k);
  const y = new Float64Array(d);
  for (let c = 0; c < k; c++) {
    const mean = model.means.row(c);
    const offset = Math.log(model.weights[c]!) - 0.5 * d * LOG_2PI;
    if (model.covarianceType === "diag") {
      const variance = model.covariances.row(c);
      let logDet = 0;
      for (let j = 0; j < d; j++) {
        if (!(variance[j]! > 0)) throw new ValueError("Matrix is not positive definite");
        logDet += Math.log(variance[j]!);
      }
      for (let i = 0; i < n; i++) {
        let total = 0;
        for (let j = 0; j < d; j++) {
          const gap = X.data[i * d + j]! - mean[j]!;
          total += (gap * gap) / variance[j]!;
        }
        out.data[i * k + c] = offset - 0.5 * logDet - 0.5 * total;
      }
      continue;
    }
    // With covariance = L L^T, the squared Mahalanobis distance is |y|^2
    // for the solution y of L y = x - mean.
    const lower = cholesky(model.covariances[c]!);
    let halfLogDet = 0;
    for (let j = 0; j < d; j++) halfLogDet += Math.log(lower.get(j, j));
    for (let i = 0; i < n; i++) {
      let total = 0;
      for (let j = 0; j < d; j++) {
        let value = X.data[i * d + j]! - mean[j]!;
        for (let m = 0; m < j; m++) value -= lower.data[j * d + m]! * y[m]!;
        y[j] = value / lower.data[j * d + j]!;
        total += y[j]! * y[j]!;
      }
      out.data[i * k + c] = offset - halfLogDet - 0.5 * total;
    }
  }
  return out;
}

/** `log(sum(exp(values)))` without overflow. */
function logSumExp(values: ArrayLike<number>): number {
  let top = -Infinity;
  for (let i = 0; i < values.length; i++) if (values[i]! > top) top = values[i]!;
  if (!Number.isFinite(top)) return top;
  let total = 0;
  for (let i = 0; i < values.length; i++) total += Math.exp(values[i]! - top);
  return top + Math.log(total);
}

/** Weights (not normalised), means and covariances from responsibilities. */
function estimate(
  X: Matrix,
  resp: Matrix,
  regCovar: number,
  covarianceType: CovarianceType,
): { counts: Float64Array; means: Matrix; covariances: Matrix[] | Matrix } {
  const n = X.rows;
  const d = X.cols;
  const k = resp.cols;
  const counts = new Float64Array(k);
  const means = new Matrix(k, d);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < k; c++) {
      const weight = resp.data[i * k + c]!;
      if (weight === 0) continue;
      counts[c]! += weight;
      const row = means.row(c);
      for (let j = 0; j < d; j++) row[j]! += weight * X.data[i * d + j]!;
    }
  }
  for (let c = 0; c < k; c++) {
    counts[c]! += 10 * Number.EPSILON;
    const row = means.row(c);
    for (let j = 0; j < d; j++) row[j]! /= counts[c]!;
  }
  if (covarianceType === "diag") {
    const variances = new Matrix(k, d);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < k; c++) {
        const weight = resp.data[i * k + c]!;
        if (weight === 0) continue;
        const row = variances.row(c);
        for (let j = 0; j < d; j++) row[j]! += weight * X.data[i * d + j]! * X.data[i * d + j]!;
      }
    }
    for (let c = 0; c < k; c++) {
      const row = variances.row(c);
      for (let j = 0; j < d; j++) {
        row[j] = row[j]! / counts[c]! - means.get(c, j) ** 2 + regCovar;
      }
    }
    return { counts, means, covariances: variances };
  }
  const covariances: Matrix[] = [];
  const gap = new Float64Array(d);
  for (let c = 0; c < k; c++) {
    const covariance = new Matrix(d, d);
    const mean = means.row(c);
    for (let i = 0; i < n; i++) {
      const weight = resp.data[i * k + c]!;
      if (weight === 0) continue;
      for (let j = 0; j < d; j++) gap[j] = X.data[i * d + j]! - mean[j]!;
      for (let a = 0; a < d; a++) {
        const scaled = weight * gap[a]!;
        for (let b = 0; b <= a; b++) covariance.data[a * d + b]! += scaled * gap[b]!;
      }
    }
    for (let a = 0; a < d; a++) {
      for (let b = 0; b <= a; b++) {
        const value = covariance.data[a * d + b]! / counts[c]!;
        covariance.data[a * d + b] = value;
        covariance.data[b * d + a] = value;
      }
      covariance.data[a * d + a]! += regCovar;
    }
    covariances.push(covariance);
  }
  return { counts, means, covariances };
}

/**
 * Fit a mixture of `k` Gaussians to the rows of `X` by expectation
 * maximisation.
 *
 * The algorithm is that of scikit-learn's `GaussianMixture` with one
 * initialisation: k-means gives the first responsibilities, and EM runs
 * until the mean log-likelihood changes by less than `tol`. The k-means
 * step draws its random numbers differently from scikit-learn, so the
 * mixture is the same when both find the same clusters and equivalent in
 * quality otherwise.
 */
export function gaussianMixture(
  X: Matrix,
  k: number,
  rng: RandomState,
  options: GaussianMixtureOptions = {},
): GaussianMixture {
  const { covarianceType = "full", regCovar = 1e-6, maxIter = 100, tol = 1e-3 } = options;
  const n = X.rows;
  if (covarianceType !== "full" && covarianceType !== "diag") {
    throw new ValueError(
      `covarianceType must be 'full' or 'diag', got: ${JSON.stringify(covarianceType)}`,
    );
  }
  if (!Number.isInteger(k) || k < 1 || k > n) {
    throw new ValueError(`gaussianMixture needs 1 <= k <= ${n} components, got: ${k}`);
  }
  if (!(regCovar >= 0)) throw new ValueError(`regCovar must not be negative, got: ${regCovar}`);

  const build = (resp: Matrix, total: number | null): GaussianMixture => {
    const { counts, means, covariances } = estimate(X, resp, regCovar, covarianceType);
    let size = total ?? 0;
    if (total === null) for (let c = 0; c < k; c++) size += counts[c]!;
    const weights = counts.map((value) => value / size);
    const rest = { weights, means, converged: false, nIter: 0, lowerBound: -Infinity };
    return covarianceType === "diag"
      ? { covarianceType, covariances: covariances as Matrix, ...rest }
      : { covarianceType, covariances: covariances as Matrix[], ...rest };
  };

  const labels = kmeans(X, k, rng).labels;
  let resp = new Matrix(n, k);
  for (let i = 0; i < n; i++) resp.data[i * k + labels[i]!] = 1;
  let model = build(resp, n);

  let lowerBound = -Infinity;
  let converged = false;
  let nIter = 0;
  for (let iteration = 1; iteration <= maxIter; iteration++) {
    const previous = lowerBound;
    // E-step: responsibilities and mean log-likelihood under the current model.
    resp = weightedLogProb(model, X);
    let total = 0;
    for (let i = 0; i < n; i++) {
      const row = resp.row(i);
      const norm = logSumExp(row);
      total += norm;
      for (let c = 0; c < k; c++) row[c] = Math.exp(row[c]! - norm);
    }
    // M-step.
    model = build(resp, null);
    lowerBound = total / n;
    nIter = iteration;
    if (Math.abs(lowerBound - previous) < tol) {
      converged = true;
      break;
    }
  }
  model.converged = converged;
  model.nIter = nIter;
  model.lowerBound = lowerBound;
  return model;
}

/** Log-likelihood of each row of `X` under the mixture. */
export function mixtureLogLikelihood(model: GaussianMixture, X: Matrix): Float64Array {
  const logProb = weightedLogProb(model, X);
  const out = new Float64Array(X.rows);
  for (let i = 0; i < X.rows; i++) out[i] = logSumExp(logProb.row(i));
  return out;
}

/** Component that most probably generated each row of `X`. */
export function mixturePredict(model: GaussianMixture, X: Matrix): Int32Array {
  const logProb = weightedLogProb(model, X);
  const k = logProb.cols;
  const out = new Int32Array(X.rows);
  for (let i = 0; i < X.rows; i++) {
    let best = 0;
    for (let c = 1; c < k; c++) {
      if (logProb.data[i * k + c]! > logProb.data[i * k + best]!) best = c;
    }
    out[i] = best;
  }
  return out;
}

/** Number of free parameters of the mixture. */
function parameterCount(model: GaussianMixture): number {
  const k = model.means.rows;
  const d = model.means.cols;
  const covariance = model.covarianceType === "full" ? (k * d * (d + 1)) / 2 : k * d;
  return covariance + k * d + k - 1;
}

/**
 * Bayesian information criterion of the mixture on the rows of `X`; lower
 * is better.
 */
export function mixtureBic(model: GaussianMixture, X: Matrix): number {
  let total = 0;
  for (const value of mixtureLogLikelihood(model, X)) total += value;
  return -2 * total + parameterCount(model) * Math.log(X.rows);
}
