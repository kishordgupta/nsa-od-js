/** Negative selection with the complete set of r-chunk detectors. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { range, uniqueRows } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link RChunkNSA}. */
export interface RChunkNSAParams extends NSAParams {
  /**
   * Features per chunk, capped at the number of features.
   *
   * @defaultValue 2
   */
  chunkSize?: number;
  /**
   * Symbols per feature within the training range. Values outside the
   * range map to extra symbols.
   *
   * @defaultValue 10
   */
  nGrid?: number;
  /**
   * Feature orders, including the original one.
   *
   * @defaultValue 8
   */
  nPermutations?: number;
}

/**
 * r-chunk NSA with full detector coverage.
 *
 * Each feature is discretised into symbols, and a chunk is a run of
 * `chunkSize` features at a fixed position. Every chunk value absent from
 * the self set is a detector. Storing the self chunks is equivalent to
 * storing all those detectors, so nothing is sampled and no detectable
 * pattern is missed. Permuting the features gives further chunk positions,
 * which removes holes that one ordering cannot see.
 *
 * The score is the average distance, in symbols, from each chunk of the
 * sample to the nearest self chunk. It is zero for training samples, so
 * `predict` flags any sample with an unseen chunk.
 *
 * `randomState` seeds the permutations.
 *
 * Reference: J. Balthrop, F. Esponda, S. Forrest and M. Glickman, "Coverage
 * and generalization in an artificial immune system," GECCO, 2002.
 */
export class RChunkNSA extends BaseNSA {
  declare readonly params: Required<RChunkNSAParams>;

  /**
   * Feature indices of every chunk position: one array of `chunkSize`
   * indices per position. Set by `fit`.
   */
  declare windows: Int32Array[];
  /** Distinct self chunks per position, one chunk per row. Set by `fit`. */
  declare selfChunks: Matrix[];

  constructor(params: RChunkNSAParams = {}) {
    super(withDefaults({ chunkSize: 2, nGrid: 10, nPermutations: 8 }, params));
  }

  /** Symbol of every value of scaled points. */
  protected symbols(Z: Matrix): Matrix {
    const { nGrid } = this.params;
    const out = new Matrix(Z.rows, Z.cols);
    for (let i = 0; i < Z.data.length; i++) {
      const value = Z.data[i]!;
      // Far values would all be equally unusual; the clip bounds them.
      const clipped = value < -10 ? -10 : value > 11 ? 11 : value;
      const symbol = Math.ceil(clipped * nGrid - 1e-9);
      // Zero, the training minimum, belongs to the first interval.
      out.data[i] = symbol === 0 && value >= -1e-9 ? 1 : symbol;
    }
    return out;
  }

  protected fitDetectors(space: SelfSpace, rng: RandomState): void {
    const d = space.nFeatures;
    const size = Math.min(this.params.chunkSize, d);
    const windows = new Map<string, Int32Array>();
    for (let index = 0; index < this.params.nPermutations; index++) {
      const order = index === 0 ? range(d) : rng.permutation(d);
      for (let i = 0; i + size <= d; i++) {
        const window = order.slice(i, i + size).sort();
        windows.set(window.join(","), window);
      }
    }
    this.windows = Array.from(windows.values()).sort((a, b) => {
      for (let k = 0; k < size; k++) if (a[k] !== b[k]) return a[k]! - b[k]!;
      return 0;
    });
    const symbols = this.symbols(space.samples);
    this.selfChunks = this.windows.map((window) => uniqueRows(symbols.selectColumns(window)).rows);
  }

  protected score(Z: Matrix): Float64Array {
    const symbols = this.symbols(Z);
    const total = new Float64Array(Z.rows);
    const d = Z.cols;
    this.windows.forEach((window, position) => {
      const chunks = this.selfChunks[position]!;
      const size = window.length;
      // Equal chunks have equal gaps, so each distinct chunk is looked up once.
      const seen = new Map<string, number>();
      const chunk = new Float64Array(size);
      for (let i = 0; i < Z.rows; i++) {
        for (let k = 0; k < size; k++) chunk[k] = symbols.data[i * d + window[k]!]!;
        const key = chunk.join(",");
        let gap = seen.get(key);
        if (gap === undefined) {
          gap = Infinity;
          for (let c = 0; c < chunks.rows; c++) {
            let distance = 0;
            for (let k = 0; k < size; k++) {
              distance += Math.abs(chunk[k]! - chunks.data[c * size + k]!);
            }
            if (distance < gap) gap = distance;
          }
          seen.set(key, gap);
        }
        total[i]! += gap;
      }
    });
    for (let i = 0; i < total.length; i++) total[i]! /= this.windows.length;
    return total;
  }
}
