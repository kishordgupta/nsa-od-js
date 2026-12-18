import { Matrix } from "./matrix.js";

/** Per-feature scaling to [0, 1], fitted on the self samples of the training data. */
export interface MinMaxScaler {
  /** Multiplier of each feature. */
  scale: Float64Array;
  /** Offset of each feature, added after scaling. */
  min: Float64Array;
  /** Smallest training value of each feature. */
  dataMin: Float64Array;
  /** Largest training value of each feature. */
  dataMax: Float64Array;
}

/**
 * Fit a scaling that maps each column of `X` to [0, 1], like scikit-learn's
 * `MinMaxScaler`. A constant column is shifted to 0 and not rescaled.
 */
export function fitMinMax(X: Matrix): MinMaxScaler {
  const dataMin = X.columnMin();
  const dataMax = X.columnMax();
  const scale = new Float64Array(X.cols);
  const min = new Float64Array(X.cols);
  for (let j = 0; j < X.cols; j++) {
    const span = dataMax[j]! - dataMin[j]!;
    scale[j] = 1 / (span < 10 * Number.EPSILON ? 1 : span);
    min[j] = -dataMin[j]! * scale[j]!;
  }
  return { scale, min, dataMin, dataMax };
}

/** Apply a fitted scaling to new rows. */
export function applyMinMax(scaler: MinMaxScaler, X: Matrix): Matrix {
  const out = new Matrix(X.rows, X.cols);
  for (let i = 0; i < X.rows; i++) {
    const offset = i * X.cols;
    for (let j = 0; j < X.cols; j++) {
      out.data[offset + j] = X.data[offset + j]! * scaler.scale[j]! + scaler.min[j]!;
    }
  }
  return out;
}
