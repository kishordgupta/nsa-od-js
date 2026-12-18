/** Negative selection on a relevant feature subset. */

import { argsort, range } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import { std } from "../core/stats.js";
import { fClassif } from "../ml/f-classif.js";
import { VDetector, type VDetectorParams } from "./v-detector.js";

/** Options of {@link NSNAD}. */
export interface NSNADParams extends VDetectorParams {
  /**
   * Share of features to keep, in (0, 1], rounded up.
   *
   * @defaultValue 0.7
   */
  featureSubsample?: number;
}

/**
 * Network-anomaly NSA with a relevant feature subset.
 *
 * Detector coverage falls quickly as features are added, so a subset is
 * chosen first. With labels, features are ranked by how well they separate
 * self from known non-self (ANOVA F). Without labels, features that repeat
 * others (highest absolute correlation) are dropped one by one.
 *
 * `featureIndices` holds the columns of `X` that the detectors use.
 *
 * Reference: N. Belhadj Aissa, M. Guerroumi and A. Derhab, "NSNAD: negative
 * selection-based network anomaly detection approach with relevant feature
 * subset," Neural Computing and Applications, 2020.
 */
export class NSNAD extends VDetector {
  declare readonly params: Required<NSNADParams>;

  constructor(params: NSNADParams = {}) {
    super(withDefaults({ featureSubsample: 0.7 }, params));
  }

  override get usesLabels(): boolean {
    return true;
  }

  protected override selectFeatures(Z: Matrix, nonself: Uint8Array): Int32Array {
    const d = Z.cols;
    const keep = Math.trunc(Math.ceil(this.params.featureSubsample * d - 1e-9));
    if (keep >= d) return range(d);
    const varying = Uint8Array.from({ length: d }, (_, j) => (std(Z.column(j)) > 1e-12 ? 1 : 0));
    const moving = range(d).filter((j) => varying[j]);
    if (nonself.some((flag) => flag !== 0)) {
      const score = new Float64Array(d);
      if (moving.length > 0) {
        const { f } = fClassif(Z.selectColumns(moving), nonself);
        moving.forEach((column, j) => {
          const value = f[j]!;
          score[column] = Number.isNaN(value)
            ? 0
            : value === Infinity
              ? Number.MAX_VALUE
              : value === -Infinity
                ? -Number.MAX_VALUE
                : value;
        });
      }
      return argsort(score, true).slice(0, keep).sort();
    }
    // Constant features carry no information about self; drop them first.
    const order = [...moving, ...range(d).filter((j) => !varying[j])];
    let selected = order.slice(0, Math.max(keep, moving.length));
    if (selected.length > keep) {
      const correlation = absoluteCorrelation(Z.selectColumns(selected));
      const m = selected.length;
      const alive = new Uint8Array(m).fill(1);
      let left = m;
      while (left > keep) {
        // Of the most correlated pair, drop the more redundant one.
        let first = -1;
        let second = -1;
        let top = -Infinity;
        for (let i = 0; i < m; i++) {
          if (!alive[i]) continue;
          for (let j = 0; j < m; j++) {
            if (alive[j] && correlation.get(i, j) > top) {
              top = correlation.get(i, j);
              first = i;
              second = j;
            }
          }
        }
        const load = (row: number): number => {
          let total = 0;
          for (let j = 0; j < m; j++) if (alive[j]) total += correlation.get(row, j);
          return total;
        };
        alive[load(first) >= load(second) ? first : second] = 0;
        left -= 1;
      }
      selected = selected.filter((_, i) => alive[i]);
    }
    return Int32Array.from(selected).sort();
  }
}

/**
 * Absolute Pearson correlation between the columns of `X`, with zeros on
 * the diagonal.
 */
function absoluteCorrelation(X: Matrix): Matrix {
  const n = X.rows;
  const m = X.cols;
  const mean = X.columnMean();
  const covariance = new Matrix(m, m);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < m; a++) {
      const gap = X.data[i * m + a]! - mean[a]!;
      for (let b = 0; b <= a; b++) {
        covariance.data[a * m + b]! += gap * (X.data[i * m + b]! - mean[b]!);
      }
    }
  }
  const factor = 1 / (n - 1);
  const spread = new Float64Array(m);
  for (let a = 0; a < m; a++) {
    for (let b = 0; b <= a; b++) {
      covariance.data[a * m + b]! *= factor;
      covariance.data[b * m + a] = covariance.data[a * m + b]!;
    }
    spread[a] = Math.sqrt(covariance.data[a * m + a]!);
  }
  const out = new Matrix(m, m);
  for (let a = 0; a < m; a++) {
    for (let b = 0; b < m; b++) {
      if (a === b) continue;
      const value = covariance.data[a * m + b]! / spread[a]! / spread[b]!;
      out.data[a * m + b] = Math.abs(Math.min(Math.max(value, -1), 1));
    }
  }
  return out;
}
