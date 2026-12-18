/** Summation in the order NumPy uses. */

/**
 * Sum of `n` values from `start` by NumPy's pairwise summation.
 *
 * `numpy.sum` and `numpy.mean` add the values of a one-dimensional array,
 * or of each row when reducing the last axis, in this order. Summing in the
 * same order gives the same result to the last bit; a plain loop does not.
 */
export function pairwiseSum(
  values: ArrayLike<number>,
  start = 0,
  n: number = values.length - start,
): number {
  if (n < 8) {
    let total = 0;
    for (let i = start; i < start + n; i++) total += values[i]!;
    return total;
  }
  if (n <= 128) {
    const r = new Float64Array(8);
    for (let j = 0; j < 8; j++) r[j] = values[start + j]!;
    let i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (let j = 0; j < 8; j++) r[j]! += values[start + i + j]!;
    }
    let total = r[0]! + r[1]! + (r[2]! + r[3]!) + (r[4]! + r[5]! + (r[6]! + r[7]!));
    for (; i < n; i++) total += values[start + i]!;
    return total;
  }
  let half = Math.floor(n / 2);
  half -= half % 8;
  return pairwiseSum(values, start, half) + pairwiseSum(values, start + half, n - half);
}

/** Mean of `n` values from `start`, like `numpy.mean` to the last bit. */
export function pairwiseMean(
  values: ArrayLike<number>,
  start = 0,
  n: number = values.length - start,
): number {
  return pairwiseSum(values, start, n) / n;
}
