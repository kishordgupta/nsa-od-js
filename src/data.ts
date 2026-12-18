/** Synthetic data and evaluation helpers. */

import { argsort } from "./core/array.js";
import { ValueError } from "./core/errors.js";
import { Matrix } from "./core/matrix.js";
import { checkRandomState, type RandomSeed } from "./core/random.js";

/** Options of {@link generateData}. */
export interface GenerateDataOptions {
  /** Number of training rows, all normal. @defaultValue 300 */
  nTrain?: number;
  /** Number of test rows. @defaultValue 200 */
  nTest?: number;
  /** Number of features. @defaultValue 2 */
  nFeatures?: number;
  /** Share of outliers in the test set, in (0, 0.5]. @defaultValue 0.1 */
  contamination?: number;
  /** Seed. @defaultValue null */
  randomState?: RandomSeed;
}

/** Data returned by {@link generateData}. */
export interface GeneratedData {
  /** Training rows: normal samples only. */
  XTrain: Matrix;
  /** Test rows: normal samples and outliers, shuffled. */
  XTest: Matrix;
  /** 1 for each outlier of `XTest`, 0 otherwise. */
  yTest: Uint8Array;
}

/** Round half to even, like Python's `round`. */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const rest = value - floor;
  if (rest !== 0.5) return Math.round(value);
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * Generate normal samples in two Gaussian clusters, with uniform outliers.
 *
 * The training set contains normal samples only, which is the setting
 * negative selection assumes. Only the test set is contaminated.
 */
export function generateData(options: GenerateDataOptions = {}): GeneratedData {
  const { nTrain = 300, nTest = 200, nFeatures = 2, contamination = 0.1 } = options;
  if (!(contamination > 0 && contamination <= 0.5)) {
    throw new ValueError("contamination must be in (0, 0.5]");
  }
  const rng = checkRandomState(options.randomState);
  const centers = [-2, 2];

  const normals = (size: number): Matrix => {
    const home = rng.randintArray(size, 0, 2);
    const out = rng.normalMatrix(size, nFeatures, 0, 0.5);
    for (let i = 0; i < size; i++) {
      const row = out.row(i);
      for (let j = 0; j < nFeatures; j++) row[j]! += centers[home[i]!]!;
    }
    return out;
  };

  const nOut = Math.max(1, roundHalfEven(nTest * contamination));
  const outliers: Float64Array[] = [];
  const limit = 2 * Math.sqrt(nFeatures / 2);
  while (outliers.length < nOut) {
    const point = rng.uniformArray(nFeatures, -6, 6);
    let gap = Infinity;
    for (const center of centers) {
      let total = 0;
      for (let j = 0; j < nFeatures; j++) total += (center - point[j]!) ** 2;
      gap = Math.min(gap, Math.sqrt(total));
    }
    if (gap > limit) outliers.push(point);
  }
  const test = Matrix.vstack([normals(nTest - nOut), Matrix.from(outliers, nFeatures)]);
  const order = rng.permutation(nTest);
  const yTest = Uint8Array.from(order, (index) => (index >= nTest - nOut ? 1 : 0));
  return { XTrain: normals(nTrain), XTest: test.selectRows(order), yTest };
}

/** Options of {@link makeMoons}. */
export interface MakeMoonsOptions {
  /** Standard deviation of the Gaussian noise added to the points. @defaultValue 0 */
  noise?: number;
  /** Seed. @defaultValue null */
  randomState?: RandomSeed;
}

/**
 * Generate points on two interleaved half circles, shuffled.
 *
 * Gives the same points as scikit-learn's `make_moons` for the same seed.
 * Use it as normal data whose shape is not a blob.
 *
 * @param nSamples Number of points.
 */
export function makeMoons(nSamples = 100, options: MakeMoonsOptions = {}): Matrix {
  const { noise = 0 } = options;
  const rng = checkRandomState(options.randomState);
  const nOuter = Math.floor(nSamples / 2);
  const nInner = nSamples - nOuter;
  const points = new Matrix(nSamples, 2);
  const angle = (i: number, n: number): number => (n > 1 ? (Math.PI * i) / (n - 1) : 0);
  for (let i = 0; i < nOuter; i++) {
    points.setRow(i, [Math.cos(angle(i, nOuter)), Math.sin(angle(i, nOuter))]);
  }
  for (let i = 0; i < nInner; i++) {
    points.setRow(nOuter + i, [
      1 - Math.cos(angle(i, nInner)),
      1 - Math.sin(angle(i, nInner)) - 0.5,
    ]);
  }
  const shuffled = points.selectRows(rng.permutation(nSamples));
  if (noise > 0) {
    const jitter = rng.normalArray(2 * nSamples, 0, noise);
    for (let i = 0; i < jitter.length; i++) shuffled.data[i]! += jitter[i]!;
  }
  return shuffled;
}

/**
 * Area under the ROC curve: the probability that a random outlier scores
 * higher than a random inlier, counting ties as one half.
 */
export function rocAuc(yTrue: ArrayLike<number>, scores: ArrayLike<number>): number {
  const n = scores.length;
  if (yTrue.length !== n) throw new ValueError("yTrue and scores must have the same length");
  const order = argsort(scores);
  let positives = 0;
  let rankSum = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && scores[order[j + 1]!] === scores[order[i]!]) j++;
    const rank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) {
      if (yTrue[order[k]!]) {
        positives++;
        rankSum += rank;
      }
    }
    i = j + 1;
  }
  const negatives = n - positives;
  if (positives === 0 || negatives === 0) {
    throw new ValueError("ROC AUC needs at least one outlier and one inlier in yTrue");
  }
  return (rankSum - (positives * (positives + 1)) / 2) / (positives * negatives);
}

/** Average precision: the area under the precision-recall curve, as a step function. */
export function averagePrecision(yTrue: ArrayLike<number>, scores: ArrayLike<number>): number {
  const n = scores.length;
  if (yTrue.length !== n) throw new ValueError("yTrue and scores must have the same length");
  const order = argsort(scores, true);
  let positives = 0;
  for (let i = 0; i < n; i++) if (yTrue[i]) positives++;
  if (positives === 0) throw new ValueError("Average precision needs at least one outlier");
  let hits = 0;
  let total = 0;
  let previousRecall = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && scores[order[j + 1]!] === scores[order[i]!]) j++;
    for (let k = i; k <= j; k++) if (yTrue[order[k]!]) hits++;
    const recall = hits / positives;
    total += (recall - previousRecall) * (hits / (j + 1));
    previousRecall = recall;
    i = j + 1;
  }
  return total;
}

/** ROC AUC and average precision of scores against true labels. */
export function evaluate(
  yTrue: ArrayLike<number>,
  scores: ArrayLike<number>,
): { rocAuc: number; averagePrecision: number } {
  return { rocAuc: rocAuc(yTrue, scores), averagePrecision: averagePrecision(yTrue, scores) };
}
