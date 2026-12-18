/** Grid-based NSA whose detectors are empty cells. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { uniqueRows } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

const MAX_ENUMERATED = 20000;

/** Options of {@link GridNSA}. */
export interface GridNSAParams extends NSAParams {
  /**
   * Maximum number of cells to keep.
   *
   * @defaultValue 128
   */
  nDetectors?: number;
  /**
   * Intervals per feature.
   *
   * @defaultValue 8
   */
  nGrid?: number;
}

/**
 * Grid-based NSA.
 *
 * Every feature is divided into `nGrid` intervals. Cells without self
 * samples are candidate detectors, and `nDetectors` of them are kept. A
 * sample matches a detector when it falls into that cell.
 *
 * The number of cells grows as `nGrid ** nFeatures`, so this detector suits
 * a handful of features. Use `RChunkNSA` or `MatrixNSA` for more.
 *
 * `randomState` seeds the choice of cells.
 *
 * Reference: K. D. Gupta and D. Dasgupta, "Negative selection algorithm
 * research and applications in the last decade: A review," IEEE
 * Transactions on Artificial Intelligence, 2022.
 */
export class GridNSA extends BaseNSA {
  declare readonly params: Required<GridNSAParams>;

  /** Integer coordinates of the detector cells, one per row. Set by `fit`. */
  declare detectors: Matrix;
  /**
   * Empty cells in the grid, or `null` when the grid is too large to
   * enumerate and cells are sampled. Set by `fit`.
   */
  declare nNonselfCells: number | null;
  /** Number of detectors kept. Set by `fit`. */
  declare detectorCount: number;

  constructor(params: GridNSAParams = {}) {
    super(withDefaults({ nDetectors: 128, nGrid: 8 }, params));
  }

  /** Coordinates in units of cells, from 0 to `nGrid`. */
  protected position(Z: Matrix): Matrix {
    const { low, high } = this.space;
    const { nGrid } = this.params;
    const d = Z.cols;
    const out = new Matrix(Z.rows, d);
    for (let j = 0; j < d; j++) {
      const side = Math.max(high[j]! - low[j]!, 1e-12);
      for (let i = 0; i < Z.rows; i++) {
        out.data[i * d + j] = ((Z.data[i * d + j]! - low[j]!) / side) * nGrid;
      }
    }
    return out;
  }

  /** Integer coordinates of the cell of each point. */
  protected cells(Z: Matrix): Matrix {
    const out = this.position(Z);
    const last = this.params.nGrid - 1;
    for (let i = 0; i < out.data.length; i++) {
      out.data[i] = Math.min(Math.max(Math.floor(out.data[i]!), 0), last);
    }
    return out;
  }

  protected fitDetectors(space: SelfSpace, rng: RandomState): void {
    const { nGrid, nDetectors } = this.params;
    const d = space.nFeatures;
    const occupied = uniqueRows(this.cells(space.samples)).rows;
    const taken = new Set<string>();
    for (let i = 0; i < occupied.rows; i++) taken.add(occupied.row(i).join(","));
    const free: Float64Array[] = [];
    if (d * Math.log(nGrid) <= Math.log(MAX_ENUMERATED)) {
      // Every cell, with the last coordinate changing fastest.
      const cell = new Float64Array(d);
      const count = nGrid ** d;
      for (let index = 0; index < count; index++) {
        if (!taken.has(cell.join(","))) free.push(cell.slice());
        for (let j = d - 1; j >= 0; j--) {
          cell[j]! += 1;
          if (cell[j]! < nGrid) break;
          cell[j] = 0;
        }
      }
      this.nNonselfCells = free.length;
    } else {
      const drawn = new Matrix(8 * nDetectors, d);
      const values = rng.randintArray(8 * nDetectors * d, 0, nGrid);
      for (let i = 0; i < values.length; i++) drawn.data[i] = values[i]!;
      const draws = uniqueRows(drawn).rows;
      for (let i = 0; i < draws.rows; i++) {
        if (!taken.has(draws.row(i).join(","))) free.push(draws.row(i));
      }
      this.nNonselfCells = null;
    }
    if (free.length === 0) {
      throw new ValueError(
        "Every grid cell contains self samples. Increase nGrid or samplingMargin.",
      );
    }
    const keep = rng.permutation(free.length).slice(0, nDetectors).sort();
    this.detectors = Matrix.from(
      Array.from(keep, (index) => free[index]!),
      d,
    );
    this.detectorCount = this.detectors.rows;
  }

  /** Half a cell minus the Chebyshev distance to the nearest detector. */
  protected score(Z: Matrix): Float64Array {
    const position = this.position(Z);
    const detectors = this.detectors;
    const d = Z.cols;
    const out = new Float64Array(Z.rows);
    for (let i = 0; i < Z.rows; i++) {
      let nearest = Infinity;
      for (let j = 0; j < detectors.rows; j++) {
        let gap = 0;
        for (let k = 0; k < d && gap < nearest; k++) {
          const side = Math.abs(position.data[i * d + k]! - (detectors.data[j * d + k]! + 0.5));
          if (side > gap) gap = side;
        }
        if (gap < nearest) nearest = gap;
      }
      out[i] = 0.5 - nearest;
    }
    return out;
  }
}
