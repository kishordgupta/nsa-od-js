/**
 * Voronoi vertices against SciPy 1.18.1 (Qhull):
 * `scipy.spatial.Voronoi(points).vertices`, compared as a set of points.
 */
import { describe, expect, test } from "vitest";
import { Matrix } from "../../src/core/matrix.js";
import { RandomState } from "../../src/core/random.js";
import { delaunay, voronoiVertices } from "../../src/ml/delaunay.js";
import { moons } from "../helpers.js";

/** `numpy.random.RandomState(seed).rand(rows, cols)`. */
function rand(seed: number, rows: number, cols: number): Matrix {
  return new Matrix(rows, cols, new RandomState(seed).uniformArray(rows * cols));
}

/** Largest distance from a row of `a` to the nearest row of `b`. */
function farthest(a: Matrix, b: Matrix): number {
  let worst = 0;
  for (let i = 0; i < a.rows; i++) {
    let best = Infinity;
    for (let j = 0; j < b.rows; j++) {
      let total = 0;
      for (let k = 0; k < a.cols; k++) total += (a.get(i, k) - b.get(j, k)) ** 2;
      best = Math.min(best, Math.sqrt(total));
    }
    worst = Math.max(worst, best);
  }
  return worst;
}

/** Number of rows inside the box, and the sum of their coordinates. */
function inside(points: Matrix, low: ArrayLike<number>, high: ArrayLike<number>) {
  let count = 0;
  const sum = new Array<number>(points.cols).fill(0);
  for (let i = 0; i < points.rows; i++) {
    const row = points.row(i);
    if (!row.every((value, k) => value >= low[k]! && value <= high[k]!)) continue;
    count++;
    row.forEach((value, k) => (sum[k]! += value));
  }
  return { count, sum };
}

describe("voronoiVertices", () => {
  test("gives the vertices of SciPy for 10 points in the plane", () => {
    const expected = Matrix.from([
      [0.2231007237166, 0.6828985956953],
      [0.2305246093301, 0.6911631839145],
      [-0.01485766867482, 0.1356795762547],
      [0.05619133861128, 0.4832558544747],
      [0.1007708987775, 0.2912906958032],
      [0.5011046314488, 0.1667503904474],
      [0.2247124223251, 0.6400925295059],
      [0.1925844221164, 0.5499492182419],
      [0.5516137736094, 0.1588706315763],
      [0.3349991617793, 0.6231980049202],
      [1.059518744833, -0.1255377524418],
    ]);
    const vertices = voronoiVertices(rand(1, 10, 2));
    expect(vertices.rows).toBe(11);
    expect(farthest(vertices, expected)).toBeLessThan(1e-10);
    expect(farthest(expected, vertices)).toBeLessThan(1e-10);
  });

  test("gives the vertices of SciPy for 7 points in space", () => {
    const expected = Matrix.from([
      [6.354731899197, 0.7257744788726, -12.08928862493],
      [0.5597812095771, -0.5569410421735, -0.9633019510175],
      [0.6949585828841, 0.8535290906706, -0.3408212285876],
      [0.7365953120957, 0.480817109998, 1.926206922437],
      [0.6680230212695, 0.4588269480687, 0.760895514702],
      [0.6212594740054, 0.408255775761, 0.7723314350383],
      [0.5110603491761, 0.7450843131601, 0.3387872213729],
      [0.1042608520456, 0.2516619123103, 0.4922963324403],
      [0.1647990078, 0.3584702074649, 0.4357436037148],
    ]);
    const vertices = voronoiVertices(rand(2, 7, 3));
    expect(vertices.rows).toBe(9);
    expect(farthest(vertices, expected)).toBeLessThan(1e-9);
    expect(farthest(expected, vertices)).toBeLessThan(1e-9);
  });

  // Number of vertices, number of them in the unit box, and the sum of those.
  test.each([
    [3, 150, 2, 281, 255, [128.330831981, 122.783970556]],
    [4, 150, 3, 819, 586, [302.402325786, 293.053144466, 294.409105947]],
    [5, 2000, 2, 3978, 3845, [1890.93327271, 1961.4080882]],
    [6, 1000, 3, 6312, 5168, [2666.61358367, 2638.34600047, 2655.17210676]],
  ])("agrees with SciPy on uniform points (seed %i: %i x %i)", (seed, n, d, total, count, sum) => {
    const vertices = voronoiVertices(rand(seed, n, d));
    expect(vertices.rows).toBe(total);
    const found = inside(vertices, new Array(d).fill(0), new Array(d).fill(1));
    expect(found.count).toBe(count);
    found.sum.forEach((value, k) => expect(value).toBeCloseTo(sum[k]!, 6));
  });

  test("agrees with SciPy on the two moons", () => {
    const X = moons();
    const vertices = voronoiVertices(X);
    expect(vertices.rows).toBe(579);
    const found = inside(
      vertices,
      X.columnMin().map((value) => value - 0.5),
      X.columnMax().map((value) => value + 0.5),
    );
    expect(found.count).toBe(566);
    expect(found.sum[0]).toBeCloseTo(277.853784474, 6);
    expect(found.sum[1]).toBeCloseTo(139.691792389, 6);
  });

  test("vertices are equidistant from the points of their simplex, and no point is closer", () => {
    for (const X of [rand(7, 60, 2), rand(8, 40, 3)]) {
      const { simplices, circumcenters } = delaunay(X);
      const width = X.cols + 1;
      expect(simplices.length).toBe(circumcenters.rows * width);
      for (let s = 0; s < circumcenters.rows; s++) {
        const center = Matrix.from([circumcenters.row(s)]);
        const gaps = Array.from({ length: X.rows }, (_, i) =>
          farthest(center, Matrix.from([X.row(i)])),
        );
        const radius = gaps[simplices[s * width]!]!;
        for (let i = 1; i < width; i++)
          expect(gaps[simplices[s * width + i]!]).toBeCloseTo(radius, 9);
        expect(Math.min(...gaps)).toBeGreaterThan(radius - 1e-9);
      }
    }
  });

  test("a grid gives the centers of its cells", () => {
    // SciPy returns each of the 20 centers once; here every cell is split
    // into two triangles with the same circumcenter.
    const grid = Matrix.from(Array.from({ length: 30 }, (_, i) => [Math.floor(i / 5), i % 5]));
    const cells = Matrix.from(
      Array.from({ length: 20 }, (_, i) => [Math.floor(i / 4) + 0.5, (i % 4) + 0.5]),
    );
    const vertices = voronoiVertices(grid);
    expect(vertices.rows).toBe(40);
    expect(farthest(vertices, cells)).toBeLessThan(1e-12);
    expect(farthest(cells, vertices)).toBeLessThan(1e-12);
  });

  test("duplicate rows count once", () => {
    const half = rand(9, 30, 2);
    const twice = voronoiVertices(Matrix.vstack([half, half]));
    const once = voronoiVertices(half);
    expect(twice.rows).toBe(once.rows);
    expect(farthest(twice, once)).toBe(0);
  });

  test("degenerate input gives no vertices instead of an error", () => {
    // SciPy raises QhullError for these.
    const line = Matrix.from(Array.from({ length: 10 }, (_, i) => [i, 2 * i]));
    expect(voronoiVertices(line).rows).toBe(0);
    const flat = rand(10, 20, 2);
    const plane = Matrix.from(
      Array.from({ length: 20 }, (_, i) => [flat.get(i, 0), flat.get(i, 1), 0]),
    );
    expect(voronoiVertices(plane).rows).toBe(0);
    expect(voronoiVertices(Matrix.from([[1, 2]])).rows).toBe(0);
    expect(
      voronoiVertices(
        Matrix.from([
          [0, 0],
          [1, 1],
          [1, 1],
          [0, 0],
        ]),
      ).rows,
    ).toBe(0);
  });

  test("cocircular and cospherical points do not fail", () => {
    const circle = Matrix.from(
      Array.from({ length: 24 }, (_, i) => [
        Math.cos((i * Math.PI) / 12),
        Math.sin((i * Math.PI) / 12),
      ]),
    );
    // Every triangle has the center of the circle as its circumcenter.
    const vertices = voronoiVertices(circle);
    expect(vertices.rows).toBe(22);
    expect(farthest(vertices, Matrix.from([[0, 0]]))).toBeLessThan(1e-12);
    const cube = Matrix.from(
      Array.from({ length: 64 }, (_, i) => [i % 4, Math.floor(i / 4) % 4, Math.floor(i / 16)]),
    );
    const centers = voronoiVertices(cube);
    expect(centers.rows).toBeGreaterThanOrEqual(27 * 5);
    for (const value of centers.data) expect(Math.abs((value % 1) - 0.5)).toBeLessThan(1e-12);
  });

  test("large inputs are fast", () => {
    const vertices = voronoiVertices(rand(11, 20000, 3));
    expect(vertices.rows).toBeGreaterThan(100000);
  });

  test("rejects other dimensions", () => {
    expect(() => delaunay(rand(12, 10, 4))).toThrow(/2 or 3 columns/);
  });
});
