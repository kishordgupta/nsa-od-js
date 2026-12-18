/**
 * Agglomerative clustering with Ward linkage, in the manner of
 * scikit-learn's `AgglomerativeClustering`.
 */

import { argsort } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import type { Matrix } from "../core/matrix.js";

/** Merge tree of {@link wardTree}. */
export interface WardTree {
  /**
   * The two nodes joined by each merge, as consecutive pairs, in order of
   * increasing distance. Nodes below `n` are samples; node `n + i` is the
   * cluster formed by merge `i`.
   */
  children: Int32Array;
  /** Ward distance between the two nodes of each merge. */
  distances: Float64Array;
}

/**
 * Build the Ward merge tree of the rows of `X`.
 *
 * Follows SciPy's `linkage(X, "ward")`, which scikit-learn uses: clusters
 * are merged along a chain of nearest neighbours, and the merges are then
 * sorted by distance. Memory use is quadratic in the number of rows.
 */
export function wardTree(X: Matrix): WardTree {
  const n = X.rows;
  const d = X.cols;
  const merges = Math.max(n - 1, 0);
  // Distances between clusters, for pairs i < j, row by row.
  const gaps = new Float64Array((n * (n - 1)) / 2);
  const at = (i: number, j: number): number =>
    i < j ? n * i - (i * (i + 1)) / 2 + (j - i - 1) : n * j - (j * (j + 1)) / 2 + (i - j - 1);
  let next = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let total = 0;
      for (let k = 0; k < d; k++) {
        const gap = X.data[i * d + k]! - X.data[j * d + k]!;
        total += gap * gap;
      }
      gaps[next++] = Math.sqrt(total);
    }
  }

  const size = new Int32Array(n).fill(1);
  const chain = new Int32Array(n);
  let chainLength = 0;
  const first = new Int32Array(merges);
  const second = new Int32Array(merges);
  const height = new Float64Array(merges);
  for (let merge = 0; merge < merges; merge++) {
    if (chainLength === 0) {
      chainLength = 1;
      for (let i = 0; i < n; i++) {
        if (size[i]! > 0) {
          chain[0] = i;
          break;
        }
      }
    }
    // Follow nearest neighbours until two clusters are nearest to each other.
    let x: number;
    let y = 0;
    let smallest: number;
    for (;;) {
      x = chain[chainLength - 1]!;
      // The previous cluster of the chain wins ties, which avoids cycles.
      if (chainLength > 1) {
        y = chain[chainLength - 2]!;
        smallest = gaps[at(x, y)]!;
      } else {
        smallest = Infinity;
      }
      for (let i = 0; i < n; i++) {
        if (size[i] === 0 || i === x) continue;
        const gap = gaps[at(x, i)]!;
        if (gap < smallest) {
          smallest = gap;
          y = i;
        }
      }
      if (chainLength > 1 && y === chain[chainLength - 2]) break;
      chain[chainLength++] = y;
    }
    chainLength -= 2;
    if (x > y) [x, y] = [y, x];
    const nx = size[x]!;
    const ny = size[y]!;
    first[merge] = x;
    second[merge] = y;
    height[merge] = smallest;
    // Cluster x is dropped and cluster y becomes the merged cluster.
    size[x] = 0;
    size[y] = nx + ny;
    for (let i = 0; i < n; i++) {
      const ni = size[i]!;
      if (ni === 0 || i === y) continue;
      const toX = gaps[at(i, x)]!;
      const toY = gaps[at(i, y)]!;
      const t = 1.0 / (nx + ny + ni);
      gaps[at(i, y)] = Math.sqrt(
        (ni + nx) * t * toX * toX + (ni + ny) * t * toY * toY - ni * t * smallest * smallest,
      );
    }
  }

  // Sort the merges by distance and name the clusters in that order.
  const order = argsort(height);
  const parent = Int32Array.from({ length: 2 * n - 1 }, (_, i) => i);
  const find = (node: number): number => {
    let root = node;
    while (parent[root] !== root) root = parent[root]!;
    while (parent[node] !== root) {
      const above = parent[node]!;
      parent[node] = root;
      node = above;
    }
    return root;
  };
  const children = new Int32Array(2 * merges);
  const distances = new Float64Array(merges);
  for (let i = 0; i < merges; i++) {
    const a = find(first[order[i]!]!);
    const b = find(second[order[i]!]!);
    children[2 * i] = Math.min(a, b);
    children[2 * i + 1] = Math.max(a, b);
    distances[i] = height[order[i]!]!;
    parent[a] = n + i;
    parent[b] = n + i;
  }
  return { children, distances };
}

/** Push `item` onto a binary min-heap, like Python's `heapq.heappush`. */
function heapPush(heap: number[], item: number): void {
  let position = heap.length;
  heap.push(item);
  while (position > 0) {
    const above = (position - 1) >> 1;
    if (!(item < heap[above]!)) break;
    heap[position] = heap[above]!;
    position = above;
  }
  heap[position] = item;
}

/** Push `item`, then remove the smallest item, like `heapq.heappushpop`. */
function heapPushPop(heap: number[], item: number): void {
  if (heap.length === 0 || !(heap[0]! < item)) return;
  // Python moves the smaller child up to a leaf, then sifts the item down.
  const end = heap.length;
  let position = 0;
  let child = 1;
  while (child < end) {
    if (child + 1 < end && !(heap[child]! < heap[child + 1]!)) child++;
    heap[position] = heap[child]!;
    position = child;
    child = 2 * position + 1;
  }
  while (position > 0) {
    const above = (position - 1) >> 1;
    if (!(item < heap[above]!)) break;
    heap[position] = heap[above]!;
    position = above;
  }
  heap[position] = item;
}

/**
 * Cut a merge tree into `nClusters` clusters and label the samples.
 *
 * The clusters are numbered as scikit-learn numbers them.
 */
export function cutTree(tree: WardTree, nClusters: number): Int32Array {
  const merges = tree.distances.length;
  const n = merges + 1;
  const { children } = tree;
  const labels = new Int32Array(n);
  if (merges === 0) return labels;
  // Nodes are stored negated, so that the heap gives the latest merge first.
  const nodes = [-(Math.max(children[2 * merges - 2]!, children[2 * merges - 1]!) + 1)];
  for (let split = 0; split < nClusters - 1; split++) {
    const merge = -nodes[0]! - n;
    heapPush(nodes, -children[2 * merge]!);
    heapPushPop(nodes, -children[2 * merge + 1]!);
  }
  nodes.forEach((node, label) => {
    const pending = [-node];
    while (pending.length > 0) {
      const item = pending.pop()!;
      if (item < n) labels[item] = label;
      else pending.push(children[2 * (item - n)]!, children[2 * (item - n) + 1]!);
    }
  });
  return labels;
}

/**
 * Cluster the rows of `X` into `nClusters` groups by Ward linkage.
 *
 * Gives the labels of scikit-learn's
 * `AgglomerativeClustering(n_clusters=nClusters).fit_predict(X)`. The
 * method is deterministic. Memory use is quadratic in the number of rows.
 *
 * @returns The cluster of each row, from 0 to `nClusters - 1`.
 */
export function agglomerative(X: Matrix, nClusters: number): Int32Array {
  if (!Number.isInteger(nClusters) || nClusters < 1 || nClusters > X.rows) {
    throw new ValueError(`agglomerative needs 1 <= nClusters <= ${X.rows}, got: ${nClusters}`);
  }
  return cutTree(wardTree(X), nClusters);
}
