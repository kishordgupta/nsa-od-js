/** ANOVA F-test of features against classes, like scikit-learn's `f_classif`. */

import { ValueError } from "../core/errors.js";
import type { Matrix } from "../core/matrix.js";
import { betainc } from "../core/stats.js";

/** Result of {@link fClassif}. */
export interface FClassifResult {
  /** F-statistic of each feature. */
  f: Float64Array;
  /** P-value of each F-statistic. */
  pValues: Float64Array;
}

/** Probability that an F(`dfn`, `dfd`) variable exceeds `x`. */
function fSurvival(dfn: number, dfd: number, x: number): number {
  if (Number.isNaN(x) || x < 0 || dfn < 1 || dfd < 1) return NaN;
  if (x === Infinity) return 0;
  return betainc(dfd / 2, dfn / 2, dfd / (dfd + dfn * x));
}

/**
 * One-way ANOVA F-statistic of every column of `X` between the classes in
 * `y`.
 *
 * A feature with a large F separates the classes well. As in scikit-learn,
 * a feature that is constant within every class gives an infinite F when
 * the class means differ, and NaN when they do not.
 *
 * @param X Samples, one per row.
 * @param y Class of each sample. Any numbers may be used as classes.
 */
export function fClassif(X: Matrix, y: ArrayLike<number | boolean>): FClassifResult {
  const n = X.rows;
  const d = X.cols;
  if (y.length !== n) {
    throw new ValueError(`X and y have inconsistent lengths: ${n}, ${y.length}`);
  }
  const classes = Array.from(new Set(Array.from(y, Number))).sort((a, b) => a - b);
  const position = new Map(classes.map((value, index) => [value, index]));
  const nClasses = classes.length;
  const counts = new Float64Array(nClasses);
  // The sums follow scikit-learn's formulas, so that the statistics round
  // the same way.
  const sums = Array.from({ length: nClasses }, () => new Float64Array(d));
  const squares = Array.from({ length: nClasses }, () => new Float64Array(d));
  for (let i = 0; i < n; i++) {
    const c = position.get(Number(y[i]))!;
    counts[c]! += 1;
    for (let j = 0; j < d; j++) {
      const value = X.data[i * d + j]!;
      sums[c]![j]! += value;
      squares[c]![j]! += value * value;
    }
  }
  const dfBetween = nClasses - 1;
  const dfWithin = n - nClasses;
  const f = new Float64Array(d);
  const pValues = new Float64Array(d);
  for (let j = 0; j < d; j++) {
    let sumSquares = 0;
    let sum = 0;
    for (let c = 0; c < nClasses; c++) {
      sumSquares += squares[c]![j]!;
      sum += sums[c]![j]!;
    }
    const squareOfSum = sum * sum;
    const total = sumSquares - squareOfSum / n;
    let between = 0;
    for (let c = 0; c < nClasses; c++) between += (sums[c]![j]! * sums[c]![j]!) / counts[c]!;
    between -= squareOfSum / n;
    const within = total - between;
    f[j] = between / dfBetween / (within / dfWithin);
    pValues[j] = fSurvival(dfBetween, dfWithin, f[j]!);
  }
  return { f, pValues };
}
