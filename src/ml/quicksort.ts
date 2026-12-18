/** Sorting in the order NumPy uses. */

/** Partitions of at most this many values are finished by insertion sort. */
const SMALL = 16;

/** NumPy's order of floats: ascending, with NaN last. */
function less(a: number, b: number): boolean {
  return a < b || (b !== b && a === a);
}

/** Heap sort of `order[low .. low + n - 1]` by `values`. */
function heapSort(values: ArrayLike<number>, order: Int32Array, low: number, n: number): void {
  // The heap is indexed from 1.
  const base = low - 1;
  const sift = (held: number, start: number, size: number): void => {
    let i = start;
    let j = start * 2;
    while (j <= size) {
      if (j < size && less(values[order[base + j]!]!, values[order[base + j + 1]!]!)) j += 1;
      if (!less(values[held]!, values[order[base + j]!]!)) break;
      order[base + i] = order[base + j]!;
      i = j;
      j += j;
    }
    order[base + i] = held;
  };
  for (let l = n >> 1; l > 0; l--) sift(order[base + l]!, l, n);
  for (let size = n; size > 1;) {
    const held = order[base + size]!;
    order[base + size] = order[base + 1]!;
    size -= 1;
    sift(held, 1, size);
  }
}

/**
 * Indices that sort `values`, like `numpy.argsort(values)` with its default
 * `kind="quicksort"`.
 *
 * That sort is not stable. This function is NumPy's introsort (median of
 * three, insertion sort for small partitions, heap sort when the recursion
 * gets too deep), step for step, so equal values come out in the same
 * order as in NumPy. Use it only to reproduce a result of NumPy that
 * depends on that order; `argsort` in `core/array` is the stable sort.
 *
 * NumPy uses another algorithm on x86 processors with AVX2 or AVX-512,
 * where equal values can come out in a different order.
 */
export function argsortQuick(values: ArrayLike<number>): Int32Array {
  const n = values.length;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  if (n < 2) return order;
  const swap = (a: number, b: number): void => {
    const held = order[a]!;
    order[a] = order[b]!;
    order[b] = held;
  };
  const key = (position: number): number => values[order[position]!]!;
  const stack: number[] = [];
  let left = 0;
  let right = n - 1;
  let depth = (31 - Math.clz32(n)) * 2;
  for (;;) {
    if (depth < 0) {
      heapSort(values, order, left, right - left + 1);
    } else {
      while (right - left + 1 > SMALL) {
        const middle = left + ((right - left) >> 1);
        if (less(key(middle), key(left))) swap(middle, left);
        if (less(key(right), key(middle))) swap(right, middle);
        if (less(key(middle), key(left))) swap(middle, left);
        const pivot = key(middle);
        let i = left;
        let j = right - 1;
        swap(middle, j);
        for (;;) {
          do i++;
          while (less(key(i), pivot));
          do j--;
          while (less(pivot, key(j)));
          if (i >= j) break;
          swap(i, j);
        }
        swap(i, right - 1);
        // The larger part waits on the stack.
        depth -= 1;
        if (i - left < right - i) {
          stack.push(i + 1, right, depth);
          right = i - 1;
        } else {
          stack.push(left, i - 1, depth);
          left = i + 1;
        }
      }
      for (let i = left + 1; i <= right; i++) {
        const held = order[i]!;
        const value = values[held]!;
        let j = i;
        while (j > left && less(value, key(j - 1))) {
          order[j] = order[j - 1]!;
          j--;
        }
        order[j] = held;
      }
    }
    if (stack.length === 0) break;
    depth = stack.pop()!;
    right = stack.pop()!;
    left = stack.pop()!;
  }
  return order;
}
