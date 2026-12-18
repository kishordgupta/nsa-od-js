import { ValueError } from "./errors.js";

/** Anything accepted as a table of samples: one row per sample. */
export type MatrixLike = Matrix | ArrayLike<ArrayLike<number>>;

/** Matrices with more rows than this do not keep their row views. */
const MAX_CACHED_ROWS = 1 << 16;

/**
 * Dense matrix of 64-bit floats stored row by row.
 *
 * Rows are samples and columns are features. `row(i)` returns a view on the
 * underlying buffer, so writing to it changes the matrix.
 */
export class Matrix {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float64Array;
  private views?: (Float64Array | undefined)[];

  constructor(rows: number, cols: number, data?: Float64Array) {
    this.rows = rows;
    this.cols = cols;
    this.data = data ?? new Float64Array(rows * cols);
    if (this.data.length !== rows * cols) {
      throw new ValueError(
        `Matrix data has ${this.data.length} values, expected ${rows} x ${cols}`,
      );
    }
  }

  /** Number of rows. */
  get length(): number {
    return this.rows;
  }

  /** Copy a matrix or an array of rows. `cols` is needed when there are no rows. */
  static from(source: MatrixLike, cols?: number): Matrix {
    if (source instanceof Matrix) return source.copy();
    const rows = source.length;
    const width = rows > 0 ? source[0]!.length : (cols ?? 0);
    const out = new Matrix(rows, width);
    for (let i = 0; i < rows; i++) {
      const row = source[i]!;
      if (row.length !== width) {
        throw new ValueError(`Row ${i} has ${row.length} values, expected ${width}`);
      }
      const offset = i * width;
      for (let j = 0; j < width; j++) out.data[offset + j] = Number(row[j]);
    }
    return out;
  }

  static zeros(rows: number, cols: number): Matrix {
    return new Matrix(rows, cols);
  }

  /** Matrix with no rows. */
  static empty(cols: number): Matrix {
    return new Matrix(0, cols);
  }

  /** Matrix with every row equal to `row`. */
  static repeatRow(row: ArrayLike<number>, rows: number): Matrix {
    const out = new Matrix(rows, row.length);
    for (let i = 0; i < rows; i++) out.setRow(i, row);
    return out;
  }

  /** Stack matrices on top of each other. `cols` is needed when `parts` may be empty. */
  static vstack(parts: readonly Matrix[], cols?: number): Matrix {
    const width = parts.length > 0 ? parts[0]!.cols : (cols ?? 0);
    let rows = 0;
    for (const part of parts) {
      if (part.cols !== width && part.rows > 0) {
        throw new ValueError(`Cannot stack matrices with ${part.cols} and ${width} columns`);
      }
      rows += part.rows;
    }
    const out = new Matrix(rows, width);
    let offset = 0;
    for (const part of parts) {
      out.data.set(part.data, offset);
      offset += part.data.length;
    }
    return out;
  }

  get(i: number, j: number): number {
    return this.data[i * this.cols + j]!;
  }

  set(i: number, j: number, value: number): void {
    this.data[i * this.cols + j] = value;
  }

  /** View on row `i`. Writing to it changes the matrix. */
  row(i: number): Float64Array {
    // Creating a view is slow next to reading it, so views are kept.
    if (this.rows > MAX_CACHED_ROWS) {
      return this.data.subarray(i * this.cols, (i + 1) * this.cols);
    }
    const views = (this.views ??= new Array<Float64Array | undefined>(this.rows));
    return (views[i] ??= this.data.subarray(i * this.cols, (i + 1) * this.cols));
  }

  setRow(i: number, values: ArrayLike<number>): void {
    this.data.set(values, i * this.cols);
  }

  /** Copy of column `j`. */
  column(j: number): Float64Array {
    const out = new Float64Array(this.rows);
    for (let i = 0; i < this.rows; i++) out[i] = this.data[i * this.cols + j]!;
    return out;
  }

  copy(): Matrix {
    return new Matrix(this.rows, this.cols, this.data.slice());
  }

  /** New matrix with the rows at `indices`, in that order. */
  selectRows(indices: ArrayLike<number>): Matrix {
    const out = new Matrix(indices.length, this.cols);
    for (let i = 0; i < indices.length; i++) out.setRow(i, this.row(indices[i]!));
    return out;
  }

  /** New matrix with the rows where `mask` is truthy. */
  filterRows(mask: ArrayLike<boolean | number>): Matrix {
    let count = 0;
    for (let i = 0; i < this.rows; i++) if (mask[i]) count++;
    const out = new Matrix(count, this.cols);
    let next = 0;
    for (let i = 0; i < this.rows; i++) if (mask[i]) out.setRow(next++, this.row(i));
    return out;
  }

  /** New matrix with the columns at `indices`, in that order. */
  selectColumns(indices: ArrayLike<number>): Matrix {
    const out = new Matrix(this.rows, indices.length);
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < indices.length; j++) {
        out.data[i * indices.length + j] = this.data[i * this.cols + indices[j]!]!;
      }
    }
    return out;
  }

  /** Copy of rows `start` (inclusive) to `end` (exclusive). */
  sliceRows(start: number, end: number = this.rows): Matrix {
    const first = Math.max(0, Math.min(start, this.rows));
    const last = Math.max(first, Math.min(end, this.rows));
    return new Matrix(
      last - first,
      this.cols,
      this.data.slice(first * this.cols, last * this.cols),
    );
  }

  /** Smallest value of each column. */
  columnMin(): Float64Array {
    const out = new Float64Array(this.cols).fill(Infinity);
    for (let i = 0; i < this.rows; i++) {
      const offset = i * this.cols;
      for (let j = 0; j < this.cols; j++) {
        const value = this.data[offset + j]!;
        if (value < out[j]!) out[j] = value;
      }
    }
    return out;
  }

  /** Largest value of each column. */
  columnMax(): Float64Array {
    const out = new Float64Array(this.cols).fill(-Infinity);
    for (let i = 0; i < this.rows; i++) {
      const offset = i * this.cols;
      for (let j = 0; j < this.cols; j++) {
        const value = this.data[offset + j]!;
        if (value > out[j]!) out[j] = value;
      }
    }
    return out;
  }

  /** Mean of each column. */
  columnMean(): Float64Array {
    const out = new Float64Array(this.cols);
    for (let i = 0; i < this.rows; i++) {
      const offset = i * this.cols;
      for (let j = 0; j < this.cols; j++) out[j]! += this.data[offset + j]!;
    }
    for (let j = 0; j < this.cols; j++) out[j]! /= Math.max(this.rows, 1);
    return out;
  }

  /** Plain nested arrays, one per row. */
  toArray(): number[][] {
    const out: number[][] = [];
    for (let i = 0; i < this.rows; i++) out.push(Array.from(this.row(i)));
    return out;
  }
}

/**
 * Validate a table of samples and copy it into a {@link Matrix}.
 *
 * Mirrors scikit-learn's `check_array`: the input must have two dimensions,
 * at least one row and one column, and only finite numbers.
 */
export function checkArray(X: MatrixLike, name = "X"): Matrix {
  if (X instanceof Matrix) {
    assertFinite(X, name);
    if (X.rows < 1 || X.cols < 1) {
      throw new ValueError(`${name} must have at least one row and one column`);
    }
    return X.copy();
  }
  if (X == null || typeof X !== "object" || typeof X.length !== "number") {
    throw new ValueError(`${name} must be an array of rows`);
  }
  if (X.length < 1) throw new ValueError(`${name} must have at least one row`);
  for (let i = 0; i < X.length; i++) {
    const row = X[i];
    if (row == null || typeof row !== "object" || typeof row.length !== "number") {
      throw new ValueError(`${name} must be an array of rows; row ${i} is not an array`);
    }
  }
  if (X[0]!.length < 1) throw new ValueError(`${name} must have at least one column`);
  for (let i = 0; i < X.length; i++) {
    const row = X[i]!;
    for (let j = 0; j < row.length; j++) {
      if (typeof row[j] !== "number") {
        throw new ValueError(`${name} must contain only numbers; found ${typeof row[j]}`);
      }
    }
  }
  const out = Matrix.from(X);
  assertFinite(out, name);
  return out;
}

function assertFinite(X: Matrix, name: string): void {
  for (let i = 0; i < X.data.length; i++) {
    if (!Number.isFinite(X.data[i]!)) {
      throw new ValueError(`${name} contains NaN or infinity`);
    }
  }
}
