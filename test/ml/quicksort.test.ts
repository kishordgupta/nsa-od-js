/** `argsortQuick` against `numpy.argsort` (NumPy 2.5, arm64). */
import { expect, test } from "vitest";
import { RandomState } from "../../src/core/random.js";
import { argsortQuick } from "../../src/ml/quicksort.js";

/** `sum(order[i] * (i + 1))`, which identifies an order. */
function checksum(order: Int32Array): number {
  let total = 0;
  for (let i = 0; i < order.length; i++) total += order[i]! * (i + 1);
  return total;
}

test("sorts values without ties like any other sort", () => {
  const values = new RandomState(0).uniformArray(500);
  const order = argsortQuick(values);
  for (let i = 1; i < order.length; i++) {
    expect(values[order[i]!]!).toBeGreaterThan(values[order[i - 1]!]!);
  }
  expect(Array.from(argsortQuick([]))).toEqual([]);
  expect(Array.from(argsortQuick([3]))).toEqual([0]);
  expect(Array.from(argsortQuick([2, 1, NaN, 0]))).toEqual([3, 1, 0, 2]);
});

test("small arrays keep ties in order", () => {
  // Up to 16 values NumPy uses insertion sort, which is stable.
  expect(Array.from(argsortQuick([1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1]))).toEqual([
    1, 3, 4, 7, 8, 9, 12, 14, 0, 2, 5, 6, 10, 11, 13, 15,
  ]);
});

test("ties come out in NumPy's order", () => {
  // np.argsort([1., 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1])
  const binary = [1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1];
  expect(Array.from(argsortQuick(binary))).toEqual([
    9, 1, 17, 3, 4, 7, 8, 18, 14, 12, 16, 15, 13, 0, 10, 6, 5, 2, 11, 19,
  ]);

  // w = np.round(np.random.RandomState(7).uniform(size=45), 1)
  const w = [
    0.1, 0.8, 0.4, 0.7, 1.0, 0.5, 0.5, 0.1, 0.3, 0.5, 0.7, 0.8, 0.4, 0.1, 0.3, 0.9, 0.2, 0.5, 0.9,
    0.0, 0.6, 1.0, 0.2, 0.5, 0.9, 0.1, 0.5, 0.8, 0.7, 0.5, 0.2, 0.5, 0.4, 0.5, 0.4, 0.8, 0.8, 0.3,
    0.6, 0.3, 0.5, 0.4, 0.7, 0.4, 0.5,
  ];
  // np.argsort(w)
  expect(Array.from(argsortQuick(w))).toEqual([
    19, 0, 25, 13, 7, 30, 16, 22, 8, 39, 37, 14, 41, 12, 34, 32, 2, 43, 40, 33, 31, 29, 6, 26, 44,
    9, 17, 23, 5, 20, 38, 42, 28, 3, 10, 27, 1, 35, 36, 11, 24, 18, 15, 21, 4,
  ]);
  // np.argsort(-w)
  expect(Array.from(argsortQuick(w.map((value) => -value)))).toEqual([
    21, 4, 18, 24, 15, 27, 35, 11, 36, 1, 10, 42, 28, 3, 38, 20, 9, 33, 31, 29, 26, 23, 44, 5, 17,
    40, 6, 2, 41, 32, 12, 34, 43, 39, 14, 37, 8, 22, 16, 30, 25, 13, 7, 0, 19,
  ]);

  // np.argsort(np.random.RandomState(3).randint(0, 5, size=300).astype(float))
  const many = argsortQuick(new RandomState(3).randintArray(300, 0, 5));
  expect(Array.from(many.slice(0, 12))).toEqual([
    74, 247, 59, 58, 57, 56, 198, 244, 254, 193, 46, 45,
  ]);
  expect(checksum(many)).toBe(6968177);
});

test("the heap sort for deep recursions matches NumPy", () => {
  // A sequence that defeats the median of three, with every value twice.
  const n = 1024;
  const k = n / 2;
  const values = new Float64Array(n);
  for (let i = 1; i <= k; i++) {
    values[i - 1] = Math.floor((i % 2 ? i : k + i - 1) / 2);
    values[k + i - 1] = i;
  }
  const order = argsortQuick(values);
  expect(Array.from(order.slice(0, 12))).toEqual([0, 2, 512, 4, 513, 6, 514, 8, 515, 10, 516, 12]);
  expect(checksum(order)).toBe(302333677);
});
