import { Matrix } from "./matrix.js";

/** Result of a nearest-neighbour query: `k` columns per query point. */
export interface Neighbors {
  /** Distances, ascending along each row. Shape `(n_points, k)`. */
  distances: Matrix;
  /** Row indices of the neighbours, row by row. Length `n_points * k`. */
  indices: Int32Array;
  k: number;
}

/** Below this many samples an exhaustive search is faster than a tree. */
const MIN_TREE_SIZE = 256;
/** Largest number of samples in a leaf of the tree. */
const LEAF_SIZE = 16;

/**
 * Exact nearest neighbours under the Euclidean distance.
 *
 * Small sets are searched exhaustively and larger ones with a k-d tree.
 * Both give the same answer: among samples at the same distance, the one
 * with the lower row index comes first.
 */
export class NearestNeighbors {
  readonly samples: Matrix;
  private tree: KDTree | null | undefined;

  constructor(samples: Matrix) {
    this.samples = samples;
  }

  private index(): KDTree | null {
    if (this.tree === undefined) {
      this.tree = this.samples.rows >= MIN_TREE_SIZE ? new KDTree(this.samples) : null;
    }
    return this.tree;
  }

  /**
   * The `k` nearest samples of each point.
   *
   * @param skipSame When true, `points` must be the fitted samples, and a
   * sample is not counted as its own neighbour.
   */
  kneighbors(points: Matrix, k: number, skipSame = false): Neighbors {
    const n = this.samples.rows;
    k = Math.max(0, Math.min(k, skipSame ? n - 1 : n));
    const distances = new Matrix(points.rows, k);
    const indices = new Int32Array(points.rows * k);
    if (k === 0) return { distances, indices, k };
    const tree = this.index();
    const best = new Float64Array(k);
    const bestIndex = new Int32Array(k);
    for (let i = 0; i < points.rows; i++) {
      best.fill(Infinity);
      bestIndex.fill(-1);
      const skip = skipSame ? i : -1;
      if (tree) tree.search(points.data, i * points.cols, skip, best, bestIndex);
      else this.scan(points.data, i * points.cols, skip, best, bestIndex);
      for (let s = 0; s < k; s++) {
        distances.data[i * k + s] = Math.sqrt(best[s]!);
        indices[i * k + s] = bestIndex[s]!;
      }
    }
    return { distances, indices, k };
  }

  /** Distance to, and index of, the nearest sample of each point. */
  nearest(points: Matrix): { distance: Float64Array; index: Int32Array } {
    const distance = new Float64Array(points.rows);
    const index = new Int32Array(points.rows);
    const tree = this.index();
    const best = new Float64Array(1);
    const bestIndex = new Int32Array(1);
    for (let i = 0; i < points.rows; i++) {
      best[0] = Infinity;
      bestIndex[0] = -1;
      if (tree) tree.search(points.data, i * points.cols, -1, best, bestIndex);
      else this.scan(points.data, i * points.cols, -1, best, bestIndex);
      distance[i] = Math.sqrt(best[0]);
      index[i] = bestIndex[0];
    }
    return { distance, index };
  }

  /** Exhaustive search; fills `best` with squared distances in ascending order. */
  private scan(
    query: Float64Array,
    offset: number,
    skip: number,
    best: Float64Array,
    bestIndex: Int32Array,
  ): void {
    const data = this.samples.data;
    const n = this.samples.rows;
    const d = this.samples.cols;
    const k = best.length;
    let worst = Infinity;
    for (let j = 0; j < n; j++) {
      if (j === skip) continue;
      const sj = j * d;
      let total = 0;
      // Stop as soon as the sample is certain to lose: the sum only grows.
      for (let c = 0; c < d && total < worst; c++) {
        const gap = query[offset + c]! - data[sj + c]!;
        total += gap * gap;
      }
      if (total < worst) {
        let slot = k - 1;
        while (slot > 0 && best[slot - 1]! > total) {
          best[slot] = best[slot - 1]!;
          bestIndex[slot] = bestIndex[slot - 1]!;
          slot--;
        }
        best[slot] = total;
        bestIndex[slot] = j;
        worst = best[k - 1]!;
      }
    }
  }
}

/** k-d tree with a bounding box per node. */
class KDTree {
  /** Sample coordinates, reordered so that every node owns a contiguous range. */
  private readonly points: Float64Array;
  /** Original row index of each reordered sample. */
  private readonly rows: Int32Array;
  private readonly d: number;
  /** Per node: first sample, one past the last sample, left child, right child. */
  private readonly nodes: Int32Array;
  /** Per node: lower corner, then upper corner, of its bounding box. */
  private readonly boxes: Float64Array;
  private nodeCount = 0;

  constructor(samples: Matrix) {
    const n = samples.rows;
    const d = samples.cols;
    this.d = d;
    const order = new Int32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
    const capacity = 2 * Math.ceil(n / Math.max(1, LEAF_SIZE >> 1)) + 1;
    this.nodes = new Int32Array(4 * capacity);
    this.boxes = new Float64Array(2 * d * capacity);
    this.build(samples.data, order, 0, n);
    this.rows = order;
    this.points = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      this.points.set(samples.data.subarray(order[i]! * d, order[i]! * d + d), i * d);
    }
  }

  private build(data: Float64Array, order: Int32Array, start: number, end: number): number {
    const d = this.d;
    const node = this.nodeCount++;
    const box = node * 2 * d;
    let widest = 0;
    let width = -1;
    for (let c = 0; c < d; c++) {
      let low = Infinity;
      let high = -Infinity;
      for (let i = start; i < end; i++) {
        const value = data[order[i]! * d + c]!;
        if (value < low) low = value;
        if (value > high) high = value;
      }
      this.boxes[box + c] = low;
      this.boxes[box + d + c] = high;
      if (high - low > width) {
        width = high - low;
        widest = c;
      }
    }
    this.nodes[4 * node] = start;
    this.nodes[4 * node + 1] = end;
    this.nodes[4 * node + 2] = -1;
    this.nodes[4 * node + 3] = -1;
    if (end - start <= LEAF_SIZE || !(width > 0)) return node;
    const part = order.subarray(start, end);
    part.sort((a, b) => data[a * d + widest]! - data[b * d + widest]! || a - b);
    const middle = (start + end) >> 1;
    this.nodes[4 * node + 2] = this.build(data, order, start, middle);
    this.nodes[4 * node + 3] = this.build(data, order, middle, end);
    return node;
  }

  /** Squared distance from a query to the bounding box of `node`. */
  private boxDistance(query: Float64Array, offset: number, node: number): number {
    const d = this.d;
    const box = node * 2 * d;
    let total = 0;
    for (let c = 0; c < d; c++) {
      const value = query[offset + c]!;
      const low = this.boxes[box + c]!;
      const high = this.boxes[box + d + c]!;
      const gap = value < low ? low - value : value > high ? value - high : 0;
      total += gap * gap;
    }
    return total;
  }

  /**
   * Fill `best` (squared distances, ascending) and `bestIndex` with the
   * nearest samples of the query at `query[offset ...]`. Samples at equal
   * distance are ordered by row index, as an exhaustive search would do.
   */
  search(
    query: Float64Array,
    offset: number,
    skip: number,
    best: Float64Array,
    bestIndex: Int32Array,
  ): void {
    this.visit(0, this.boxDistance(query, offset, 0), query, offset, skip, best, bestIndex);
  }

  private visit(
    node: number,
    bound: number,
    query: Float64Array,
    offset: number,
    skip: number,
    best: Float64Array,
    bestIndex: Int32Array,
  ): void {
    const k = best.length;
    if (bound > best[k - 1]!) return;
    const left = this.nodes[4 * node + 2]!;
    if (left < 0) {
      const d = this.d;
      const points = this.points;
      const end = this.nodes[4 * node + 1]!;
      for (let i = this.nodes[4 * node]!; i < end; i++) {
        const row = this.rows[i]!;
        if (row === skip) continue;
        const pi = i * d;
        const worst = best[k - 1]!;
        let total = 0;
        // Stop as soon as the sample is certain to lose: the sum only grows.
        for (let c = 0; c < d && total <= worst; c++) {
          const gap = query[offset + c]! - points[pi + c]!;
          total += gap * gap;
        }
        if (total > worst || (total === worst && row > bestIndex[k - 1]!)) continue;
        let slot = k - 1;
        while (
          slot > 0 &&
          (best[slot - 1]! > total || (best[slot - 1] === total && bestIndex[slot - 1]! > row))
        ) {
          best[slot] = best[slot - 1]!;
          bestIndex[slot] = bestIndex[slot - 1]!;
          slot--;
        }
        best[slot] = total;
        bestIndex[slot] = row;
      }
      return;
    }
    const right = this.nodes[4 * node + 3]!;
    const leftBound = this.boxDistance(query, offset, left);
    const rightBound = this.boxDistance(query, offset, right);
    if (leftBound <= rightBound) {
      this.visit(left, leftBound, query, offset, skip, best, bestIndex);
      this.visit(right, rightBound, query, offset, skip, best, bestIndex);
    } else {
      this.visit(right, rightBound, query, offset, skip, best, bestIndex);
      this.visit(left, leftBound, query, offset, skip, best, bestIndex);
    }
  }
}
