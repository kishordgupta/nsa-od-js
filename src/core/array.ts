import { Matrix } from "./matrix.js";

/** Indices that sort `values`; ties keep their order. */
export function argsort(values: ArrayLike<number>, descending = false): Int32Array {
  const order = new Int32Array(values.length);
  for (let i = 0; i < order.length; i++) order[i] = i;
  // Typed-array sort is not guaranteed to be stable, so break ties by index.
  if (descending) {
    order.sort((a, b) => values[b]! - values[a]! || a - b);
  } else {
    order.sort((a, b) => values[a]! - values[b]! || a - b);
  }
  return order;
}

/** Index of the smallest value (the first one on ties), or -1 when empty. */
export function argmin(values: ArrayLike<number>): number {
  let best = -1;
  let bestValue = Infinity;
  for (let i = 0; i < values.length; i++) {
    if (best < 0 || values[i]! < bestValue) {
      best = i;
      bestValue = values[i]!;
    }
  }
  return best;
}

/** Index of the largest value (the first one on ties), or -1 when empty. */
export function argmax(values: ArrayLike<number>): number {
  let best = -1;
  let bestValue = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (best < 0 || values[i]! > bestValue) {
      best = i;
      bestValue = values[i]!;
    }
  }
  return best;
}

export function sum(values: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i]!;
  return total;
}

/** `0, 1, ..., n - 1`. */
export function range(n: number): Int32Array {
  const out = new Int32Array(n);
  for (let i = 0; i < n; i++) out[i] = i;
  return out;
}

/** Indices where `mask` is truthy. */
export function flatnonzero(mask: ArrayLike<boolean | number>): Int32Array {
  let count = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) count++;
  const out = new Int32Array(count);
  let next = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) out[next++] = i;
  return out;
}

/** Values of `values` where `mask` is truthy. */
export function filterValues(
  values: ArrayLike<number>,
  mask: ArrayLike<boolean | number>,
): Float64Array {
  const index = flatnonzero(mask);
  const out = new Float64Array(index.length);
  for (let i = 0; i < index.length; i++) out[i] = values[index[i]!]!;
  return out;
}

/** Values of `values` at `indices`. */
export function take(values: ArrayLike<number>, indices: ArrayLike<number>): Float64Array {
  const out = new Float64Array(indices.length);
  for (let i = 0; i < indices.length; i++) out[i] = values[indices[i]!]!;
  return out;
}

/** Join arrays of numbers into one `Float64Array`. */
export function concat(...parts: ArrayLike<number>[]): Float64Array {
  let size = 0;
  for (const part of parts) size += part.length;
  const out = new Float64Array(size);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

/** Euclidean length of a vector. */
export function norm(vector: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < vector.length; i++) total += vector[i]! * vector[i]!;
  return Math.sqrt(total);
}

/** Squared Euclidean distance between two vectors. */
export function squaredDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < a.length; i++) {
    const gap = a[i]! - b[i]!;
    total += gap * gap;
  }
  return total;
}

/** Euclidean distance between two vectors. */
export function distance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  return Math.sqrt(squaredDistance(a, b));
}

/** Dot product of two vectors. */
export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < a.length; i++) total += a[i]! * b[i]!;
  return total;
}

/** Euclidean length of each row. */
export function rowNorms(points: Matrix): Float64Array {
  const out = new Float64Array(points.rows);
  for (let i = 0; i < points.rows; i++) out[i] = norm(points.row(i));
  return out;
}

/** Matrix of Euclidean distances between the rows of `a` and the rows of `b`. */
export function cdist(a: Matrix, b: Matrix): Matrix {
  const out = new Matrix(a.rows, b.rows);
  const d = a.cols;
  for (let i = 0; i < a.rows; i++) {
    const ai = i * d;
    for (let j = 0; j < b.rows; j++) {
      const bj = j * d;
      let total = 0;
      for (let k = 0; k < d; k++) {
        const gap = a.data[ai + k]! - b.data[bj + k]!;
        total += gap * gap;
      }
      out.data[i * b.rows + j] = Math.sqrt(total);
    }
  }
  return out;
}

/** Distance from every row of `points` to `point`. */
export function distancesTo(points: Matrix, point: ArrayLike<number>): Float64Array {
  const out = new Float64Array(points.rows);
  const d = points.cols;
  for (let i = 0; i < points.rows; i++) {
    let total = 0;
    for (let k = 0; k < d; k++) {
      const gap = points.data[i * d + k]! - point[k]!;
      total += gap * gap;
    }
    out[i] = Math.sqrt(total);
  }
  return out;
}

function compareRows(points: Matrix, a: number, b: number): number {
  for (let k = 0; k < points.cols; k++) {
    const gap = points.data[a * points.cols + k]! - points.data[b * points.cols + k]!;
    if (gap !== 0) return gap;
  }
  return 0;
}

/**
 * Distinct rows in lexicographic order, like `numpy.unique(points, axis=0)`.
 *
 * `inverse[i]` is the position of row `i` in the result.
 */
export function uniqueRows(points: Matrix): { rows: Matrix; inverse: Int32Array } {
  const order = Array.from({ length: points.rows }, (_, i) => i);
  order.sort((a, b) => compareRows(points, a, b) || a - b);
  const keep: number[] = [];
  const inverse = new Int32Array(points.rows);
  for (let i = 0; i < order.length; i++) {
    if (i === 0 || compareRows(points, order[i - 1]!, order[i]!) !== 0) keep.push(order[i]!);
    inverse[order[i]!] = keep.length - 1;
  }
  return { rows: points.selectRows(keep), inverse };
}
