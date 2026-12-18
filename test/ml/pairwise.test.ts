/** `pairwiseSum` against `numpy.sum` and `numpy.mean`. */
import { expect, test } from "vitest";
import { RandomState } from "../../src/core/random.js";
import { pairwiseMean, pairwiseSum } from "../../src/ml/pairwise.js";

test("sums in NumPy's order", () => {
  // x = np.random.RandomState(7).uniform(size=45 + 600)[45:]
  const rng = new RandomState(7);
  rng.uniformArray(45);
  const x = rng.uniformArray(600);
  expect(pairwiseSum(x)).toBe(297.47290470055043); // np.sum(x)
  expect(pairwiseSum(x, 0, 7)).toBe(3.809137329231244); // np.sum(x[:7])
  expect(pairwiseSum(x, 0, 133)).toBe(65.67818280254212); // np.sum(x[:133])
  expect(pairwiseMean(x, 0, 20)).toBe(0.49989286489941154); // np.mean(x[:20])
  expect(pairwiseSum(x.subarray(40), 0, 20)).toBe(pairwiseSum(x, 40, 20));
  expect(pairwiseSum([])).toBe(0);
});
