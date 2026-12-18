/**
 * Ward clustering against scikit-learn 1.10.0 (SciPy 1.18.1):
 * `AgglomerativeClustering(n_clusters=k).fit_predict(X)`.
 */
import { describe, expect, test } from "vitest";
import { Matrix } from "../../src/core/matrix.js";
import { RandomState } from "../../src/core/random.js";
import { agglomerative, cutTree, wardTree } from "../../src/ml/agglomerative.js";
import { moons } from "../helpers.js";

/** `numpy.random.RandomState(seed).rand(rows, cols)`. */
function rand(seed: number, rows: number, cols: number): Matrix {
  return new Matrix(rows, cols, new RandomState(seed).uniformArray(rows * cols));
}

/** Labels written as one base-16 digit per sample. */
const digits = (text: string): number[] => Array.from(text, (digit) => parseInt(digit, 16));

/** Rename clusters in order of first appearance, to compare partitions. */
function canonical(labels: ArrayLike<number>): number[] {
  const names = new Map<number, number>();
  return Array.from(labels, (label) => {
    if (!names.has(label)) names.set(label, names.size);
    return names.get(label)!;
  });
}

const grid = Matrix.from(
  Array.from({ length: 30 }, (_, index) => [Math.floor(index / 5), index % 5]),
);

const cases: [string, () => Matrix, number, string][] = [
  ["40 uniform points in 2-D", () => rand(1, 40, 2), 5, "0222000002101202131010234024412323130431"],
  [
    "150 uniform points in 5-D",
    () => rand(2, 150, 5),
    12,
    "336a3037221b910131372308630928112807194505854b87357039025480004230140224624b" +
      "10666732575a50b0a8557523b2a816a0b801600a08a6339760493364469a208338770148a9",
  ],
  [
    "150 uniform points in 5-D, two clusters",
    () => rand(2, 150, 5),
    2,
    "110010101111010111101100010010111000101000001100100010010100001110110111011" +
      "110000011000000100000001111001000100100000000110000101101100010011000011000",
  ],
  [
    "two moons",
    moons,
    8,
    "706724271436026535700544740323516470003675511421615704120630441337246107314" +
      "215044027257722313000510632401727370015210346146154000650114723126476041153" +
      "762235162505601160132401074721443744257570104653532211153471244505742306105" +
      "044234255364511021643015456221412410002711403343050242110303105152376020410",
  ],
  // Many equal distances: ties are broken as SciPy breaks them.
  ["a 6 x 5 grid", () => grid, 4, "220002200022000220003311133111"],
];

describe("agglomerative", () => {
  test.each(cases)("gives the partition of scikit-learn: %s", (_, make, k, expected) => {
    const labels = agglomerative(make(), k);
    expect(canonical(labels)).toEqual(canonical(digits(expected)));
    expect(new Set(labels).size).toBe(k);
  });

  test.each(cases)("numbers the clusters like scikit-learn: %s", (_, make, k, expected) => {
    expect(Array.from(agglomerative(make(), k))).toEqual(digits(expected));
  });

  test("builds the merge tree of scikit-learn", () => {
    const tree = wardTree(rand(3, 8, 2));
    expect(Array.from(tree.children)).toEqual([4, 5, 0, 7, 3, 8, 1, 10, 6, 9, 2, 12, 11, 13]);
    const distances = [
      0.0268871657905365, 0.171741757138505, 0.295681285659488, 0.323034932118738,
      0.430384325477766, 0.559673401822344, 1.21399625223929,
    ];
    tree.distances.forEach((value, i) => expect(value).toBeCloseTo(distances[i]!, 12));
    expect(Array.from(cutTree(tree, 3))).toEqual([0, 1, 2, 1, 1, 1, 0, 0]);
  });

  test("handles the trivial numbers of clusters", () => {
    const X = rand(4, 12, 3);
    expect(Array.from(agglomerative(X, 1))).toEqual(new Array(12).fill(0));
    expect(new Set(agglomerative(X, 12)).size).toBe(12);
    expect(Array.from(agglomerative(rand(4, 1, 3), 1))).toEqual([0]);
  });

  test("puts duplicate rows in the same cluster", () => {
    const half = rand(5, 20, 2);
    const labels = agglomerative(Matrix.vstack([half, half]), 6);
    for (let i = 0; i < 20; i++) expect(labels[i + 20]).toBe(labels[i]);
  });

  test("rejects an impossible number of clusters", () => {
    expect(() => agglomerative(rand(6, 5, 2), 0)).toThrow(/nClusters/);
    expect(() => agglomerative(rand(6, 5, 2), 6)).toThrow(/nClusters/);
  });
});
