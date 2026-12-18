/** Data shared by the tests; the same sets as in the Python test suite. */
import { readFileSync } from "node:fs";
import { Matrix } from "../src/core/matrix.js";
import { generateData, type GeneratedData } from "../src/data.js";

let cachedData: GeneratedData | undefined;
let cachedMoons: Matrix | undefined;

/** Two Gaussian clusters: 200 normal training rows, 200 test rows with 20% outliers. */
export function data(): GeneratedData {
  cachedData ??= generateData({ nTrain: 200, nTest: 200, contamination: 0.2, randomState: 3 });
  return cachedData;
}

/** 300 points on two interleaved half circles (scikit-learn's `make_moons`). */
export function moons(): Matrix {
  cachedMoons ??= Matrix.from(
    JSON.parse(
      readFileSync(new URL("./fixtures/moons.json", import.meta.url), "utf8"),
    ) as number[][],
  );
  return cachedMoons;
}

/** Share of truthy values. */
export function share(values: ArrayLike<number | boolean>): number {
  let count = 0;
  for (let i = 0; i < values.length; i++) if (values[i]) count++;
  return count / values.length;
}

/** Largest absolute difference between two arrays of the same length. */
export function maxDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Infinity;
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i]! - b[i]!));
  return worst;
}
