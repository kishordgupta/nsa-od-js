import { ValueError } from "./errors.js";
import { Matrix } from "./matrix.js";

/**
 * Lower-triangular Cholesky factor `L` of a symmetric positive definite
 * matrix, with `L L^T = a`.
 */
export function cholesky(a: Matrix): Matrix {
  const n = a.rows;
  const out = new Matrix(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let total = a.get(i, j);
      for (let k = 0; k < j; k++) total -= out.get(i, k) * out.get(j, k);
      if (i === j) {
        if (!(total > 0)) throw new ValueError("Matrix is not positive definite");
        out.set(i, j, Math.sqrt(total));
      } else {
        out.set(i, j, total / out.get(j, j));
      }
    }
  }
  return out;
}

/** Solve `L y = b` for a lower-triangular `L`. */
export function solveLower(lower: Matrix, b: ArrayLike<number>): Float64Array {
  const n = lower.rows;
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let total = b[i]!;
    for (let k = 0; k < i; k++) total -= lower.get(i, k) * y[k]!;
    y[i] = total / lower.get(i, i);
  }
  return y;
}

/**
 * Eigenvalues (ascending) and eigenvectors of a symmetric matrix, by the
 * cyclic Jacobi method. Column `j` of `vectors` belongs to `values[j]`.
 */
export function eigh(a: Matrix): { values: Float64Array; vectors: Matrix } {
  const n = a.rows;
  const work = a.copy();
  const v = new Matrix(n, n);
  for (let i = 0; i < n; i++) v.set(i, i, 1);
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += work.get(p, q) ** 2;
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = work.get(p, q);
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (work.get(q, q) - work.get(p, p)) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = work.get(k, p);
          const akq = work.get(k, q);
          work.set(k, p, c * akp - s * akq);
          work.set(k, q, s * akp + c * akq);
        }
        for (let k = 0; k < n; k++) {
          const apk = work.get(p, k);
          const aqk = work.get(q, k);
          work.set(p, k, c * apk - s * aqk);
          work.set(q, k, s * apk + c * aqk);
        }
        for (let k = 0; k < n; k++) {
          const vkp = v.get(k, p);
          const vkq = v.get(k, q);
          v.set(k, p, c * vkp - s * vkq);
          v.set(k, q, s * vkp + c * vkq);
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort(
    (i, j) => work.get(i, i) - work.get(j, j),
  );
  const values = new Float64Array(n);
  const vectors = new Matrix(n, n);
  for (let j = 0; j < n; j++) {
    values[j] = work.get(order[j]!, order[j]!);
    for (let i = 0; i < n; i++) vectors.set(i, j, v.get(i, order[j]!));
  }
  return { values, vectors };
}
