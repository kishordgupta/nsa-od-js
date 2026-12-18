/** NSA on a grid file of the feature space. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argmax, range } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link GFRNSA}. */
export interface GFRNSAParams extends SphereParams {
  /**
   * Largest number of self samples in a cell.
   *
   * @defaultValue 8
   */
  leafSize?: number;
}

/** Corners of the cells of a grid file: row `i` of each matrix is cell `i`. */
export interface GridFileCells {
  /** Lower corner of every cell. */
  low: Matrix;
  /** Upper corner of every cell. */
  high: Matrix;
}

/**
 * Grid-file NSA.
 *
 * The space is split in half along its longest side until a cell holds at
 * most `leafSize` self samples. Every cell, including empty ones, then gets
 * an equal share of candidates. Regions crowded with self samples are split
 * finely and so receive more, smaller detectors than open space.
 *
 * Reference: W. Chen, X. Ding, T. Li and T. Yang, "Negative selection
 * algorithm based on grid file of the feature space," Knowledge-Based
 * Systems, 2014.
 */
export class GFRNSA extends BaseSphereNSA {
  declare readonly params: Required<GFRNSAParams>;

  /** Lower and upper corner of every cell. Set by `fit`. */
  declare cells: GridFileCells;

  constructor(params: GFRNSAParams = {}) {
    super(withDefaults({ leafSize: 8 }, params));
  }

  /** Split the box into cells of at most `leafSize` self samples. */
  protected split(space: SelfSpace): GridFileCells {
    const samples = space.samples;
    const d = space.nFeatures;
    const lows: Float64Array[] = [];
    const highs: Float64Array[] = [];
    const stack: { low: Float64Array; high: Float64Array; members: Int32Array }[] = [
      { low: space.low, high: space.high, members: range(samples.rows) },
    ];
    const smallest = Math.max(space.selfRadius, 1e-6);
    const side = new Float64Array(d);
    while (stack.length > 0) {
      const { low, high, members } = stack.pop()!;
      for (let k = 0; k < d; k++) side[k] = high[k]! - low[k]!;
      const axis = argmax(side);
      if (members.length <= this.params.leafSize || high[axis]! - low[axis]! <= smallest) {
        lows.push(low);
        highs.push(high);
        continue;
      }
      const middle = (low[axis]! + high[axis]!) / 2;
      const leftHigh = high.slice();
      const rightLow = low.slice();
      leftHigh[axis] = middle;
      rightLow[axis] = middle;
      stack.push({
        low,
        high: leftHigh,
        members: members.filter((row) => samples.get(row, axis) < middle),
      });
      stack.push({
        low: rightLow,
        high,
        members: members.filter((row) => !(samples.get(row, axis) < middle)),
      });
    }
    return { low: Matrix.from(lows, d), high: Matrix.from(highs, d) };
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    this.cells = this.split(space);
    const { low, high } = this.cells;
    const d = space.nFeatures;
    const order = rng.permutation(low.rows);
    // Round-robin over cells, so an early stop stays balanced.
    const budget = this.budget;
    const points = new Matrix(budget, d);
    for (let i = 0; i < budget; i++) {
      const cell = order[i % order.length]! * d;
      for (let k = 0; k < d; k++) {
        const from = low.data[cell + k]!;
        points.data[i * d + k] = from + (high.data[cell + k]! - from) * rng.random();
      }
    }
    return this.mature(space, points);
  }
}
