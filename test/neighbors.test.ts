import { describe, expect, test } from "vitest";
import { Matrix } from "../src/core/matrix.js";
import { NearestNeighbors } from "../src/core/neighbors.js";
import { RandomState } from "../src/core/random.js";

/** Reference: full sort of all distances, ties by row index. */
function reference(
  samples: Matrix,
  point: ArrayLike<number>,
  k: number,
  skip = -1,
): [number, number][] {
  const all: [number, number][] = [];
  for (let j = 0; j < samples.rows; j++) {
    if (j === skip) continue;
    let total = 0;
    for (let c = 0; c < samples.cols; c++) total += (point[c]! - samples.get(j, c)) ** 2;
    all.push([Math.sqrt(total), j]);
  }
  return all.sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, k);
}

describe.each([
  ["small set (exhaustive search)", 60, 3],
  ["large set (k-d tree)", 1500, 2],
  ["large set, many features", 900, 12],
  ["one feature", 700, 1],
])("%s", (_, n, d) => {
  const rng = new RandomState(n + d);
  const samples = rng.normalMatrix(n, d);
  // Duplicates and points on a grid produce exact ties.
  for (let i = 0; i < 40; i++) samples.setRow(n - 1 - i, samples.row(i % 7));
  for (let i = 100; i < Math.min(n, 300); i++) {
    for (let c = 0; c < d; c++) samples.set(i, c, Math.round(samples.get(i, c)));
  }
  const index = new NearestNeighbors(samples);
  const queries = Matrix.vstack([rng.normalMatrix(50, d, 0, 2), samples.sliceRows(0, 30)]);

  test.each([1, 3, 10])("k = %i", (k) => {
    const found = index.kneighbors(queries, k);
    for (let i = 0; i < queries.rows; i++) {
      const expected = reference(samples, queries.row(i), k);
      for (let s = 0; s < k; s++) {
        expect(found.distances.get(i, s)).toBe(expected[s]![0]);
        expect(found.indices[i * k + s]).toBe(expected[s]![1]);
      }
    }
  });

  test("nearest", () => {
    const found = index.nearest(queries);
    for (let i = 0; i < queries.rows; i++) {
      const [distance, row] = reference(samples, queries.row(i), 1)[0]!;
      expect(found.distance[i]).toBe(distance);
      expect(found.index[i]).toBe(row);
    }
  });

  test("a sample is not its own neighbour", () => {
    const found = index.kneighbors(samples, 2, true);
    for (let i = 0; i < n; i += 13) {
      const expected = reference(samples, samples.row(i), 2, i);
      for (let s = 0; s < 2; s++) {
        expect(found.distances.get(i, s)).toBe(expected[s]![0]);
        expect(found.indices[i * 2 + s]).toBe(expected[s]![1]);
      }
    }
  });
});

test("k is limited to the number of samples", () => {
  const index = new NearestNeighbors(Matrix.from([[0], [1], [3]]));
  expect(index.kneighbors(Matrix.from([[0.9]]), 10).k).toBe(3);
  expect(index.kneighbors(Matrix.from([[0], [1], [3]]), 10, true).k).toBe(2);
  expect(Array.from(index.kneighbors(Matrix.from([[0.9]]), 2).indices)).toEqual([1, 0]);
});

test("identical samples", () => {
  const samples = Matrix.repeatRow([1, 2], 500);
  const found = new NearestNeighbors(samples).kneighbors(Matrix.from([[1, 2]]), 3);
  expect(Array.from(found.indices)).toEqual([0, 1, 2]);
  expect(Array.from(found.distances.data)).toEqual([0, 0, 0]);
});
