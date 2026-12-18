import { expect, test } from "vitest";
import { makeMoons } from "../src/data.js";
import { maxDifference, moons } from "./helpers.js";

test("makeMoons gives the points of scikit-learn", () => {
  // The fixture was written by sklearn.datasets.make_moons(300, noise=0.05, random_state=0).
  const points = makeMoons(300, { noise: 0.05, randomState: 0 });
  expect(maxDifference(points.data, moons().data)).toBeLessThan(1e-11);
  expect(makeMoons(7).rows).toBe(7);
});
