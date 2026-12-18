/** Binary (string) negative selection. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { uniqueRows } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { median, quantile } from "../core/stats.js";
import type { SelfSpace } from "../space.js";

/** Matching rule of {@link BinaryNSA}. */
export type MatchRule = "hamming" | "rcb" | "rchunk";

const MATCH_RULES: readonly string[] = ["hamming", "rcb", "rchunk"];

/** Options of {@link BinaryNSA}. */
export interface BinaryNSAParams extends NSAParams {
  /**
   * Maximum number of detectors to keep.
   *
   * @defaultValue 128
   */
  nDetectors?: number;
  /**
   * Approximate string length. Every feature gets at least three bits, so
   * the string is longer when there are many features.
   *
   * @defaultValue 32
   */
  nBits?: number;
  /**
   * Matching threshold. For `"hamming"`, the largest number of differing
   * bits that still match. For `"rcb"`, the number of consecutive equal
   * bits that match. For `"rchunk"`, the chunk length. `null` chooses a
   * value that lets candidates survive.
   *
   * @defaultValue null
   */
  r?: number | null;
  /**
   * Matching rule.
   *
   * @defaultValue "hamming"
   */
  matchRule?: MatchRule;
  /**
   * Candidate budget; `null` uses `max(2000, 20 * nDetectors)`.
   *
   * @defaultValue null
   */
  maxCandidates?: number | null;
}

/** Evenly spaced values from `start` to `stop`, like `numpy.linspace`. */
function linspace(start: number, stop: number, num: number): Float64Array {
  const out = new Float64Array(num);
  if (num === 1) {
    out[0] = start;
    return out;
  }
  const div = num - 1;
  const delta = stop - start;
  const step = delta / div;
  for (let i = 0; i < num; i++) out[i] = (step !== 0 ? i * step : (i / div) * delta) + start;
  out[num - 1] = stop;
  return out;
}

/**
 * Binary NSA with Hamming, r-contiguous-bits or r-chunk matching.
 *
 * Samples are encoded as bit strings with a thermometer code: each feature
 * gets evenly spaced thresholds and one bit per threshold. Random strings
 * that match a self string are discarded. The rest are detectors.
 *
 * The score is the matching margin of the best detector plus, when it
 * matches, the share of detectors that match.
 *
 * Reference: S. Forrest, A. S. Perelson, L. Allen and R. Cherukuri,
 * "Self-nonself discrimination in a computer," IEEE Symposium on Security
 * and Privacy, 1994.
 */
export class BinaryNSA extends BaseNSA {
  declare readonly params: Required<BinaryNSAParams>;

  /**
   * Detector strings, one per row, with one column per bit (0 or 1). Set
   * by `fit`.
   */
  declare detectors: Matrix;
  /**
   * First bit of each detector's chunk; zero for the other rules. Set by
   * `fit`.
   */
  declare chunkStarts: Int32Array;
  /** Matching threshold in use. Set by `fit`. */
  declare r: number;
  /** String length in use. Set by `fit`. */
  declare nBits: number;
  /** Number of detectors kept. Set by `fit`. */
  declare detectorCount: number;

  constructor(params: BinaryNSAParams = {}) {
    super(
      withDefaults(
        { nDetectors: 128, nBits: 32, r: null, matchRule: "hamming", maxCandidates: null },
        params,
      ),
    );
  }

  // -- encoding -----------------------------------------------------------

  /** Bit strings of scaled points, one per row. */
  protected encode(Z: Matrix): Matrix {
    const d = Z.cols;
    const perFeature = Math.max(3, Math.floor(this.params.nBits / d));
    // The outer thresholds sit just past the training range, so values
    // outside it get codes that no self sample has.
    const levels = linspace(-1e-9, 1 + 1e-9, perFeature);
    const out = new Matrix(Z.rows, d * perFeature);
    for (let i = 0; i < Z.rows; i++) {
      for (let j = 0; j < d; j++) {
        const value = Z.data[i * d + j]!;
        const offset = (i * d + j) * perFeature;
        for (let level = 0; level < perFeature; level++) {
          out.data[offset + level] = value > levels[level]! ? 1 : 0;
        }
      }
    }
    return out;
  }

  // -- matching -----------------------------------------------------------

  /** Per-rule similarity, oriented so that larger means closer. */
  protected agreement(strings: Matrix, detector: ArrayLike<number>, start: number): Float64Array {
    const rule = this.params.matchRule;
    const bits = strings.cols;
    const out = new Float64Array(strings.rows);
    const first = rule === "rchunk" ? start : 0;
    const last = rule === "rchunk" ? Math.min(start + this.r, bits) : bits;
    for (let i = 0; i < strings.rows; i++) {
      const offset = i * bits;
      if (rule === "hamming" || rule === "rchunk") {
        let differing = 0;
        for (let k = first; k < last; k++) {
          if (strings.data[offset + k] !== detector[k]) differing++;
        }
        out[i] = -differing;
      } else {
        let run = 0;
        let longest = 0;
        for (let k = 0; k < bits; k++) {
          run = strings.data[offset + k] === detector[k] ? run + 1 : 0;
          if (run > longest) longest = run;
        }
        out[i] = longest;
      }
    }
    return out;
  }

  /** Matching margin of an agreement; positive means a match. */
  protected margin(agreement: number): number {
    const r = this.r ?? 0;
    const rule = this.params.matchRule;
    const offset = rule === "hamming" ? r : rule === "rchunk" ? 0 : -r;
    return agreement + offset + 0.5;
  }

  protected fitDetectors(space: SelfSpace, rng: RandomState): void {
    const { matchRule, nDetectors } = this.params;
    if (!MATCH_RULES.includes(matchRule)) {
      throw new ValueError(
        `matchRule must be 'hamming', 'rcb' or 'rchunk', got: ${JSON.stringify(matchRule)}`,
      );
    }
    const selfStrings = uniqueRows(this.encode(space.samples)).rows;
    this.nBits = selfStrings.cols;
    const lowest = matchRule === "hamming" ? 0 : 1;
    const given = this.params.r;
    if (given !== null && !(lowest <= given && given <= this.nBits)) {
      throw new ValueError(
        `r must be in [${lowest}, ${this.nBits}] for ` +
          `matchRule=${JSON.stringify(matchRule)}, got: ${String(given)}`,
      );
    }
    const budget = this.params.maxCandidates || Math.max(2000, 20 * nDetectors);
    // Encoding random points yields only strings a sample could have.
    let strings = uniqueRows(this.encode(space.sample(rng, budget))).rows;
    strings = strings.selectRows(rng.permutation(strings.rows));
    this.r = given !== null ? given : this.chooseR(strings, selfStrings);
    let starts: Int32Array = new Int32Array(strings.rows);
    if (matchRule === "rchunk") {
      starts = rng.randintArray(strings.rows, 0, this.nBits - this.r + 1);
    }
    const detectors: number[] = [];
    const kept: number[] = [];
    for (let index = 0; index < strings.rows; index++) {
      const agreement = this.agreement(selfStrings, strings.row(index), starts[index]!);
      let closest = -Infinity;
      for (let i = 0; i < agreement.length; i++) {
        if (agreement[i]! > closest) closest = agreement[i]!;
      }
      if (this.margin(closest) > 0) continue;
      detectors.push(index);
      kept.push(starts[index]!);
      if (detectors.length >= nDetectors) break;
    }
    if (detectors.length === 0) {
      throw new ValueError(
        "No detector survived negative selection. For 'hamming' " +
          "reduce r; for 'rcb' and 'rchunk' increase it.",
      );
    }
    this.detectors = strings.selectRows(detectors);
    this.chunkStarts = Int32Array.from(kept);
    this.detectorCount = detectors.length;
  }

  /** Matching threshold that lets candidates survive. */
  protected chooseR(strings: Matrix, selfStrings: Matrix): number {
    const rule = this.params.matchRule;
    if (rule === "rchunk") {
      return Math.min(
        this.nBits,
        2 * Math.max(3, Math.floor(this.params.nBits / this.nFeaturesIn)),
      );
    }
    const count = Math.min(strings.rows, 200);
    const closest = new Float64Array(count);
    for (let index = 0; index < count; index++) {
      const agreement = this.agreement(selfStrings, strings.row(index), 0);
      let best = -Infinity;
      for (let i = 0; i < agreement.length; i++) if (agreement[i]! > best) best = agreement[i]!;
      closest[index] = best;
    }
    if (rule === "hamming") {
      // Half of the candidates survive, up to one bit in twenty.
      const limit = Math.max(1, Math.floor(this.nBits / 20));
      return Math.trunc(Math.min(Math.max(-median(closest) - 1, 0), limit));
    }
    return Math.trunc(Math.min(quantile(closest, 0.25) + 1, this.nBits));
  }

  protected score(Z: Matrix): Float64Array {
    const strings = this.encode(Z);
    const best = new Float64Array(Z.rows).fill(-Infinity);
    const matches = new Float64Array(Z.rows);
    for (let j = 0; j < this.detectors.rows; j++) {
      const agreement = this.agreement(strings, this.detectors.row(j), this.chunkStarts[j]!);
      for (let i = 0; i < agreement.length; i++) {
        const margin = this.margin(agreement[i]!);
        if (margin > best[i]!) best[i] = margin;
        if (margin > 0) matches[i]! += 1;
      }
    }
    for (let i = 0; i < best.length; i++) best[i] = best[i]! + matches[i]! / this.detectorCount;
    return best;
  }
}
