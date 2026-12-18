/** Boundary-fixed NSA. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { uniqueRows } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { quantileSorted, searchSorted, sorted } from "../core/stats.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link FBNSA}. */
export interface FBNSAParams extends NSAParams {
  /**
   * `"constant"` uses equal cells (CFB-NSA). `"variable"` adapts the cell
   * edges of each feature to its quantiles, giving small cells where self
   * is dense (VFB-NSA).
   *
   * @defaultValue "constant"
   */
  detectorSize?: "constant" | "variable";
  /**
   * Cell width in scaled space; the target mean width when variable. `null`
   * uses twice the self radius.
   *
   * @defaultValue null
   */
  cellSize?: number | null;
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
 * Boundary-fixed NSA: one layer of cells around the self region.
 *
 * The space is divided into cells. Cells holding self samples form the self
 * region, and the cells touching it form a closed layer of detectors.
 * Everything at or beyond that layer is non-self. The result depends only
 * on the training samples, so there is no random generation and no detector
 * count to tune.
 *
 * `randomState` is accepted for a uniform interface; the result is
 * deterministic.
 *
 * Reference: D. Li, S. Liu and H. Zhang, "Negative selection algorithm with
 * constant detectors for anomaly detection," Applied Soft Computing, 2015.
 */
export class FBNSA extends BaseNSA {
  declare readonly params: Required<FBNSAParams>;

  /** Cell edges of every feature, ascending. Set by `fit`. */
  declare edges: Float64Array[];
  /** Integer coordinates of the self cells, one per row. Set by `fit`. */
  declare selfCells: Matrix;
  /**
   * Integer coordinates of the boundary cells that share a face with a self
   * cell, one per row. Set by `fit`.
   */
  declare detectors: Matrix;
  /** Number of boundary cells. Set by `fit`. */
  declare detectorCount: number;
  /**
   * For every self cell and feature, whether the face below (even index)
   * and above (odd index) borders non-self. Set by `fit`.
   */
  declare protected openFaces: Uint8Array;
  /** Lower corner of every self cell. Set by `fit`. */
  declare protected cellLow: Matrix;
  /** Upper corner of every self cell. Set by `fit`. */
  declare protected cellHigh: Matrix;

  constructor(params: FBNSAParams = {}) {
    super(withDefaults({ detectorSize: "constant", cellSize: null }, params));
  }

  protected fitDetectors(space: SelfSpace, _rng: RandomState): void {
    const { detectorSize } = this.params;
    if (detectorSize !== "constant" && detectorSize !== "variable") {
      throw new ValueError(
        `detectorSize must be 'constant' or 'variable', got: ${JSON.stringify(detectorSize)}`,
      );
    }
    const width = this.params.cellSize || Math.max(2 * space.selfRadius, 1e-6);
    this.edges = [];
    for (let j = 0; j < space.nFeatures; j++) {
      const low = space.low[j]!;
      const high = space.high[j]!;
      const count = Math.trunc(Math.min(Math.max(Math.ceil((high - low) / width), 1), 10000));
      let edges = linspace(low, high, count + 1);
      if (detectorSize === "variable" && count > 2) {
        edges = FBNSA.quantileEdges(space.samples.column(j), low, high, count, width);
      }
      this.edges.push(edges);
    }
    this.learnCells(space.samples);
  }

  /** Blend even and quantile edges, keeping cells between w/4 and 2w. */
  protected static quantileEdges(
    values: Float64Array,
    low: number,
    high: number,
    count: number,
    width: number,
  ): Float64Array {
    const ordered = sorted(values);
    const inner = Array.from(linspace(0, 1, count + 1), (q) => quantileSorted(ordered, q));
    const edges = [low];
    for (const edge of sorted([...inner, high])) {
      const last = edges[edges.length - 1]!;
      if (edge - last < width / 4) continue;
      const parts = Math.trunc(Math.ceil((edge - last) / (2 * width)));
      const steps = linspace(last, edge, parts + 1);
      for (let i = 1; i < steps.length; i++) edges.push(steps[i]!);
    }
    edges[edges.length - 1] = high;
    return Float64Array.from(edges);
  }

  /** Integer coordinates of the cell of each point. */
  protected cells(Z: Matrix): Matrix {
    const d = Z.cols;
    const out = new Matrix(Z.rows, d);
    for (let j = 0; j < d; j++) {
      const edges = this.edges[j]!;
      for (let i = 0; i < Z.rows; i++) {
        const index = searchSorted(edges, Z.data[i * d + j]!, "right") - 1;
        out.data[i * d + j] = Math.min(Math.max(index, 0), edges.length - 2);
      }
    }
    return out;
  }

  /** Set the self cells of `samples` and the layer of detectors around them. */
  protected learnCells(samples: Matrix): void {
    this.selfCells = uniqueRows(this.cells(samples)).rows;
    const n = this.selfCells.rows;
    const d = this.selfCells.cols;
    const known = new Set<string>();
    for (let i = 0; i < n; i++) known.add(this.selfCells.row(i).join(","));
    // For every self cell, which of its 2d faces border non-self?
    this.openFaces = new Uint8Array(n * d * 2);
    const layer: Float64Array[] = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        for (let side = 0; side < 2; side++) {
          const other = this.selfCells.row(i).slice();
          other[j]! += side === 0 ? -1 : 1;
          if (known.has(other.join(","))) continue;
          this.openFaces[(i * d + j) * 2 + side] = 1;
          if (other[j]! >= 0 && other[j]! < this.edges[j]!.length - 1) layer.push(other);
        }
      }
    }
    this.detectors = uniqueRows(Matrix.from(layer, d)).rows;
    this.detectorCount = this.detectors.rows;
    this.cellLow = new Matrix(n, d);
    this.cellHigh = new Matrix(n, d);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        const cell = this.selfCells.data[i * d + j]!;
        this.cellLow.data[i * d + j] = this.edges[j]![cell]!;
        this.cellHigh.data[i * d + j] = this.edges[j]![cell + 1]!;
      }
    }
  }

  /** Signed distance to the surface of the self region. */
  protected score(Z: Matrix): Float64Array {
    const n = this.selfCells.rows;
    const d = this.selfCells.cols;
    const low = this.cellLow.data;
    const high = this.cellHigh.data;
    const out = new Float64Array(Z.rows);
    for (let i = 0; i < Z.rows; i++) {
      const point = Z.row(i);
      let nearest = Infinity;
      let index = -1;
      for (let c = 0; c < n; c++) {
        let total = 0;
        for (let k = 0; k < d; k++) {
          const gap = Math.max(low[c * d + k]! - point[k]!, point[k]! - high[c * d + k]!, 0);
          total += gap * gap;
        }
        const distance = Math.sqrt(total);
        if (index < 0 || distance < nearest) {
          nearest = distance;
          index = c;
        }
      }
      if (nearest > 0) {
        out[i] = nearest;
        continue;
      }
      let depth = Infinity;
      // A cell with no open face is at least one cell width deep.
      let width = Infinity;
      for (let k = 0; k < d; k++) {
        const below = point[k]! - low[index * d + k]!;
        const above = high[index * d + k]! - point[k]!;
        if (this.openFaces[(index * d + k) * 2] && below < depth) depth = below;
        if (this.openFaces[(index * d + k) * 2 + 1] && above < depth) depth = above;
        width = Math.min(width, high[index * d + k]! - low[index * d + k]!);
      }
      out[i] = -Math.min(depth, width);
    }
    return out;
  }
}
