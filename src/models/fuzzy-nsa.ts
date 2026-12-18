/** NSA with fuzzy rule detectors. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { argsort, uniqueRows } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link FuzzyNSA}. */
export interface FuzzyNSAParams extends NSAParams {
  /**
   * Maximum number of rules to keep.
   *
   * @defaultValue 128
   */
  nDetectors?: number;
  /**
   * Fuzzy sets per feature.
   *
   * @defaultValue 8
   */
  nGrid?: number;
  /**
   * Conditions per rule, capped at the number of features.
   *
   * @defaultValue 2
   */
  ruleSize?: number;
  /**
   * Highest truth value a rule may reach on a self sample, in (0, 1].
   *
   * @defaultValue 0.2
   */
  tolerance?: number;
  /**
   * Candidate budget; `null` uses `max(2000, 20 * nDetectors)`.
   *
   * @defaultValue null
   */
  maxCandidates?: number | null;
}

/**
 * Sum of `n` values from `start`, in the order of NumPy's pairwise
 * summation, so that means agree with `numpy.mean` to the last bit.
 */
function pairwiseSum(values: Float64Array, start: number, n: number): number {
  if (n < 8) {
    let total = 0;
    for (let i = 0; i < n; i++) total += values[start + i]!;
    return total;
  }
  if (n <= 128) {
    let r0 = values[start]!;
    let r1 = values[start + 1]!;
    let r2 = values[start + 2]!;
    let r3 = values[start + 3]!;
    let r4 = values[start + 4]!;
    let r5 = values[start + 5]!;
    let r6 = values[start + 6]!;
    let r7 = values[start + 7]!;
    let i = 8;
    for (; i < n - (n % 8); i += 8) {
      r0 += values[start + i]!;
      r1 += values[start + i + 1]!;
      r2 += values[start + i + 2]!;
      r3 += values[start + i + 3]!;
      r4 += values[start + i + 4]!;
      r5 += values[start + i + 5]!;
      r6 += values[start + i + 6]!;
      r7 += values[start + i + 7]!;
    }
    let total = r0 + r1 + (r2 + r3) + (r4 + r5 + (r6 + r7));
    for (; i < n; i++) total += values[start + i]!;
    return total;
  }
  let half = Math.floor(n / 2);
  half -= half % 8;
  return pairwiseSum(values, start, half) + pairwiseSum(values, start + half, n - half);
}

/** Round half to even at `digits` significant digits; returns digits and exponent. */
function significantDigits(value: number, digits: number): { digits: string; exponent: number } {
  // `toExponential` rounds exact ties up; Python rounds them to even.
  const long = value.toExponential(digits + 30);
  const mantissa = long.slice(0, long.indexOf("e")).replace(".", "");
  const tail = mantissa.slice(digits);
  const tie = tail[0] === "5" && /^0*$/.test(tail.slice(1));
  if (tie && Number(mantissa[digits - 1]) % 2 === 0) {
    return {
      digits: mantissa.slice(0, digits),
      exponent: Number(long.slice(long.indexOf("e") + 1)),
    };
  }
  const short = value.toExponential(digits - 1);
  return {
    digits: short.slice(0, short.indexOf("e")).replace(".", ""),
    exponent: Number(short.slice(short.indexOf("e") + 1)),
  };
}

/** Format a number like Python's `format(value, ".4g")`. */
function formatGeneral(value: number, precision = 4): string {
  if (Number.isNaN(value)) return "nan";
  if (!Number.isFinite(value)) return value > 0 ? "inf" : "-inf";
  const sign = value < 0 || Object.is(value, -0) ? "-" : "";
  if (value === 0) return `${sign}0`;
  const { digits, exponent } = significantDigits(Math.abs(value), precision);
  // Trailing zeros of the fraction are dropped, and the point with them.
  const join = (whole: string, fraction: string): string => {
    const kept = fraction.replace(/0+$/, "");
    return kept.length > 0 ? `${whole}.${kept}` : whole;
  };
  if (exponent < -4 || exponent >= precision) {
    const size = String(Math.abs(exponent)).padStart(2, "0");
    return `${sign}${join(digits[0]!, digits.slice(1))}e${exponent < 0 ? "-" : "+"}${size}`;
  }
  if (exponent < 0) return sign + join("0", "0".repeat(-exponent - 1) + digits);
  return sign + join(digits.slice(0, exponent + 1), digits.slice(exponent + 1));
}

/**
 * Fuzzy-rule NSA.
 *
 * Detectors are rules such as "feature 3 is high and feature 7 is low",
 * built from overlapping triangular fuzzy sets. A rule is kept when its
 * truth value stays low for every self sample. Because each rule uses few
 * features, the detectors are readable (see {@link FuzzyNSA.rules}) and do
 * not lose their reach as features are added.
 *
 * Reference: J. Gomez, F. Gonzalez and D. Dasgupta, "An immuno-fuzzy
 * approach to anomaly detection," FUZZ-IEEE, 2003.
 */
export class FuzzyNSA extends BaseNSA {
  declare readonly params: Required<FuzzyNSAParams>;

  /** Features used by each rule, one rule per row. Set by `fit`. */
  declare ruleFeatures: Matrix;
  /**
   * Index of the fuzzy set required for each of those features. Set by
   * `fit`.
   */
  declare ruleSets: Matrix;
  /** Number of rules kept. Set by `fit`. */
  declare detectorCount: number;

  constructor(params: FuzzyNSAParams = {}) {
    super(
      withDefaults(
        { nDetectors: 128, nGrid: 8, ruleSize: 2, tolerance: 0.2, maxCandidates: null },
        params,
      ),
    );
  }

  /** Coordinates in units of fuzzy sets. */
  protected position(Z: Matrix): Matrix {
    const { low, high } = this.space;
    const steps = Math.max(this.params.nGrid - 1, 1);
    const d = Z.cols;
    const out = new Matrix(Z.rows, d);
    for (let j = 0; j < d; j++) {
      const side = Math.max(high[j]! - low[j]!, 1e-12);
      for (let i = 0; i < Z.rows; i++) {
        out.data[i * d + j] = ((Z.data[i * d + j]! - low[j]!) / side) * steps;
      }
    }
    return out;
  }

  /**
   * Truth of each rule (columns) for each point (rows): the minimum of its
   * memberships.
   */
  protected truth(Z: Matrix, features: Matrix, sets: Matrix): Matrix {
    const position = this.position(Z);
    const d = Z.cols;
    const size = features.cols;
    const out = new Matrix(Z.rows, features.rows);
    for (let i = 0; i < Z.rows; i++) {
      for (let rule = 0; rule < features.rows; rule++) {
        let truth = 1;
        for (let column = 0; column < size; column++) {
          const at = position.data[i * d + features.data[rule * size + column]!]!;
          const gap = Math.abs(at - sets.data[rule * size + column]!);
          truth = Math.min(truth, Math.max(1 - gap, 0));
        }
        out.data[i * features.rows + rule] = truth;
      }
    }
    return out;
  }

  protected fitDetectors(space: SelfSpace, rng: RandomState): void {
    const { nDetectors, nGrid, tolerance } = this.params;
    const d = space.nFeatures;
    const size = Math.min(this.params.ruleSize, d);
    const budget = this.params.maxCandidates || Math.max(2000, 20 * nDetectors);
    const candidates = new Matrix(budget, 2 * size);
    const keys = rng.uniformArray(budget * d);
    for (let i = 0; i < budget; i++) {
      const chosen = argsort(keys.subarray(i * d, (i + 1) * d))
        .slice(0, size)
        .sort();
      candidates.row(i).set(chosen);
    }
    const drawn = rng.randintArray(budget * size, 0, nGrid);
    for (let i = 0; i < budget; i++) {
      candidates.row(i).set(drawn.subarray(i * size, (i + 1) * size), size);
    }
    let rules = uniqueRows(candidates).rows;
    rules = rules.selectRows(rng.permutation(rules.rows));
    const columns = Array.from({ length: size }, (_, k) => k);
    const features = rules.selectColumns(columns);
    const sets = rules.selectColumns(columns.map((k) => k + size));

    const highest = new Float64Array(rules.rows);
    for (let start = 0; start < space.samples.rows; start += 512) {
      const truth = this.truth(space.samples.sliceRows(start, start + 512), features, sets);
      for (let i = 0; i < truth.rows; i++) {
        for (let rule = 0; rule < truth.cols; rule++) {
          const value = truth.data[i * truth.cols + rule]!;
          if (value > highest[rule]!) highest[rule] = value;
        }
      }
    }
    const tolerant: number[] = [];
    for (let rule = 0; rule < highest.length; rule++) {
      if (highest[rule]! <= tolerance) tolerant.push(rule);
    }
    if (tolerant.length === 0) {
      throw new ValueError(
        "No detector survived negative selection. Increase tolerance, nGrid or ruleSize.",
      );
    }
    // Prefer rules next to self: they mark the boundary most sharply.
    const order = argsort(
      tolerant.map((rule) => highest[rule]!),
      true,
    );
    const near = Array.from(order.subarray(0, Math.floor(nDetectors / 2)), (i) => tolerant[i]!);
    const taken = new Set(near);
    const others = tolerant.filter((rule) => !taken.has(rule));
    const rest = rng.permutation(others).slice(0, Math.max(nDetectors - near.length, 0));
    const keep = [...near, ...rest];
    this.ruleFeatures = features.selectRows(keep);
    this.ruleSets = sets.selectRows(keep);
    this.detectorCount = keep.length;
  }

  /** Truth of the strongest rule above the tolerance. */
  protected score(Z: Matrix): Float64Array {
    const { tolerance } = this.params;
    const out = new Float64Array(Z.rows);
    for (let start = 0; start < Z.rows; start += 1024) {
      const truth = this.truth(Z.sliceRows(start, start + 1024), this.ruleFeatures, this.ruleSets);
      const rules = truth.cols;
      for (let i = 0; i < truth.rows; i++) {
        let strongest = -Infinity;
        for (let rule = 0; rule < rules; rule++) {
          const value = truth.data[i * rules + rule]!;
          if (value > strongest) strongest = value;
        }
        // The mean separates samples whose strongest rule ties.
        const mean = pairwiseSum(truth.data, i * rules, rules) / rules;
        out[start + i] = strongest - tolerance + 1e-3 * mean - 1e-3;
      }
    }
    return out;
  }

  /**
   * The rules as text, with ranges in original units.
   *
   * @param featureNames Name of every feature. `null` uses `x0`, `x1`, ...
   */
  rules(featureNames: ArrayLike<string> | null = null): string[] {
    this.checkFitted();
    const { low, high } = this.space;
    const steps = Math.max(this.params.nGrid - 1, 1);
    const { min: offset, scale } = this.scaler;
    const size = this.ruleFeatures.cols;
    const lines: string[] = [];
    for (let rule = 0; rule < this.ruleFeatures.rows; rule++) {
      const parts: string[] = [];
      for (let column = 0; column < size; column++) {
        const feature = this.ruleFeatures.data[rule * size + column]!;
        const index = this.ruleSets.data[rule * size + column]!;
        const step = (high[feature]! - low[feature]!) / steps;
        const center = low[feature]! + index * step;
        const from = (center - step - offset[feature]!) / scale[feature]!;
        const to = (center + step - offset[feature]!) / scale[feature]!;
        const name = featureNames !== null ? featureNames[feature]! : `x${feature}`;
        parts.push(`${name} in (${formatGeneral(from)}, ${formatGeneral(to)})`);
      }
      lines.push(`IF ${parts.join(" AND ")} THEN non-self`);
    }
    return lines;
  }
}
