/**
 * Each detector must do what its name and documentation say: the grid,
 * string, rule and multi-shape detectors, and the two online ones.
 */
import { describe, expect, test } from "vitest";
import type { BaseNSA } from "../src/base/nsa.js";
import { ValueError } from "../src/core/errors.js";
import { Matrix } from "../src/core/matrix.js";
import { RandomState } from "../src/core/random.js";
import { applyMinMax } from "../src/core/scaler.js";
import { BinaryNSA, type MatchRule } from "../src/models/binary-nsa.js";
import { FBNSA } from "../src/models/fb-nsa.js";
import { FuzzyNSA } from "../src/models/fuzzy-nsa.js";
import { GFRNSA } from "../src/models/gf-rnsa.js";
import { GridNSA } from "../src/models/grid-nsa.js";
import { MultiShapeNSA, type DetectorShape } from "../src/models/multi-shape-nsa.js";
import { OALFBNSA } from "../src/models/oalfb-nsa.js";
import { OALIDetector } from "../src/models/oali-detector.js";
import { RChunkNSA } from "../src/models/rchunk-nsa.js";
import { data, maxDifference, moons, share } from "./helpers.js";

/** Rows of a matrix as text, to compare cells like tuples. */
function keys(cells: Matrix): Set<string> {
  return new Set(cells.toArray().map((row) => row.join(",")));
}

/** Differences between neighbouring values. */
function diff(values: ArrayLike<number>): number[] {
  return Array.from({ length: values.length - 1 }, (_, i) => values[i + 1]! - values[i]!);
}

const ptp = (values: number[]): number => Math.max(...values) - Math.min(...values);

test("grid detectors are empty cells", () => {
  const model = new GridNSA({ nDetectors: 1000, randomState: 0 }).fit(moons());
  const occupied = keys(model["cells"](model.space.samples));
  for (const cell of keys(model.detectors)) expect(occupied.has(cell)).toBe(false);
  expect(occupied.size + model.nNonselfCells!).toBe(64);
});

test("grid file splits crowded regions", () => {
  const X = moons();
  const model = new GFRNSA({ leafSize: 5, randomState: 0 }).fit(X);
  const { low, high } = model.cells;
  let box = 1;
  for (let k = 0; k < low.cols; k++) box *= model.space.high[k]! - model.space.low[k]!;
  let volume = 0;
  for (let i = 0; i < low.rows; i++) {
    let cell = 1;
    for (let k = 0; k < low.cols; k++) cell *= high.get(i, k) - low.get(i, k);
    volume += cell;
  }
  expect(Math.abs(volume - box)).toBeLessThanOrEqual(1e-8 + 1e-5 * Math.abs(box));
  expect(low.rows).toBeGreaterThan(X.rows / 5);
});

test.each(["constant", "variable"] as const)("boundary layer encloses self (%s)", (size) => {
  const X = moons();
  const model = new FBNSA({ detectorSize: size }).fit(X);
  const selfCells = keys(model.selfCells);
  const detectors = keys(model.detectors);
  for (const cell of detectors) expect(selfCells.has(cell)).toBe(false);
  for (const cell of model.selfCells.toArray()) {
    for (const step of [
      [0, 1],
      [1, 0],
    ]) {
      const next = `${cell[0]! + step[0]!},${cell[1]! + step[1]!}`;
      expect(selfCells.has(next) || detectors.has(next)).toBe(true);
    }
  }
  // Deterministic: the seed has no influence.
  const again = new FBNSA({ detectorSize: size, randomState: 9 }).fit(X);
  expect(maxDifference(model.decisionFunction(X), again.decisionFunction(X))).toBe(0);
});

test("variable boundary cells vary", () => {
  const constant = new FBNSA().fit(moons());
  const variable = new FBNSA({ detectorSize: "variable" }).fit(moons());
  expect(ptp(diff(constant.edges[0]!))).toBeLessThan(1e-9);
  expect(ptp(diff(variable.edges[0]!))).toBeGreaterThan(1e-3);
});

test("binary rules", () => {
  const { XTrain } = data();
  for (const rule of ["hamming", "rcb", "rchunk"] as const) {
    const model = new BinaryNSA({ matchRule: rule, randomState: 0 }).fit(XTrain);
    const strings = model["encode"](model.space.samples);
    expect(model.detectors.rows).toBeGreaterThan(0);
    for (let j = 0; j < model.detectors.rows; j++) {
      const detector = model.detectors.row(j);
      const start = model.chunkStarts[j]!;
      for (let i = 0; i < strings.rows; i++) {
        const equal = Array.from(strings.row(i), (bit, k) => bit === detector[k]);
        if (rule === "hamming") {
          expect(equal.filter((flag) => !flag).length).toBeGreaterThan(model.r);
        } else if (rule === "rchunk") {
          expect(equal.slice(start, start + model.r).every(Boolean)).toBe(false);
        } else {
          const width = model.r;
          for (let k = 0; k + width <= model.nBits; k++) {
            expect(equal.slice(k, k + width).every(Boolean)).toBe(false);
          }
        }
      }
    }
  }
  const xor = new BinaryNSA({ matchRule: "xor" as MatchRule });
  expect(() => xor.fit(XTrain)).toThrow(ValueError);
  expect(() => xor.fit(XTrain)).toThrow(/matchRule/);
  expect(() => new BinaryNSA({ r: 99 }).fit(XTrain)).toThrow(ValueError);
  expect(() => new BinaryNSA({ r: 99 }).fit(XTrain)).toThrow(/r must be/);
});

test("binary uses every feature", () => {
  // Regression: 0.x silently ignored features beyond `nBits`.
  const rng = new RandomState(0);
  const X = new Matrix(100, 60, rng.uniformArray(100 * 60));
  const model = new BinaryNSA({ nBits: 32, randomState: 0 }).fit(X);
  expect(model.nBits).toBe(180);
  const first = X.sliceRows(0, 1);
  const changed = first.copy();
  changed.set(0, 59, 1 - changed.get(0, 59));
  const a = model["encode"](changed).data;
  const b = model["encode"](first).data;
  expect(a.some((bit, k) => bit !== b[k])).toBe(true);
});

test("rchunk detects exactly unseen chunks", () => {
  const rng = new RandomState(0);
  const X = new Matrix(60, 5, Float64Array.from(rng.randintArray(60 * 5, 0, 4)));
  const model = new RChunkNSA({ nGrid: 3, randomState: 0 }).fit(X);
  expect(Array.from(model.decisionFunction(X)).every((value) => value === 0)).toBe(true);
  const fresh = new Matrix(300, 5, Float64Array.from(rng.randintArray(300 * 5, 0, 4)));
  const unseen = new Uint8Array(fresh.rows);
  for (const window of model.windows) {
    const seen = keys(X.selectColumns(window));
    fresh
      .selectColumns(window)
      .toArray()
      .forEach((row, i) => {
        if (!seen.has(row.join(","))) unseen[i] = 1;
      });
  }
  // Symbols merge values 0 and 1/3, which share the first interval.
  const scale = model["symbols"](applyMinMax(model.scaler, fresh));
  expect(Math.min(...scale.data)).toBeGreaterThanOrEqual(1);
  const flagged = model.isNonself(fresh);
  expect(flagged.some(Boolean)).toBe(true);
  expect(flagged.every((flag, i) => !flag || unseen[i] === 1)).toBe(true);
});

test("multi-shape detectors exclude self balls", () => {
  const X = moons();
  const model = new MultiShapeNSA({ randomState: 0 }).fit(X);
  const counts = Object.values(model.shapeCounts);
  expect(counts.reduce((a, b) => a + b, 0)).toBe(model.detectorCount);
  expect(Math.min(...counts)).toBeGreaterThan(0);
  const samples = model.space.samples;
  const pad = model.space.selfRadius;
  const directions = new RandomState(0).normalMatrix(40, 2);
  const shell = new Matrix(samples.rows * 40, 2);
  for (let i = 0; i < samples.rows; i++) {
    for (let j = 0; j < 40; j++) {
      const size = Math.hypot(directions.get(j, 0), directions.get(j, 1));
      for (let k = 0; k < 2; k++) {
        shell.set(i * 40 + j, k, samples.get(i, k) + (0.99 * pad * directions.get(j, k)) / size);
      }
    }
  }
  expect(Math.max(...model.scoreScaled(shell))).toBeLessThanOrEqual(1e-9);
  const only = new MultiShapeNSA({ shapes: ["box"], randomState: 0 }).fit(X);
  expect(only.shapeCounts.box).toBe(only.detectorCount);
  const cone = new MultiShapeNSA({ shapes: ["cone" as DetectorShape] });
  expect(() => cone.fit(X)).toThrow(ValueError);
  expect(() => cone.fit(X)).toThrow(/shapes/);
});

test("fuzzy rules are readable and tolerant", () => {
  const model = new FuzzyNSA({ tolerance: 0.1, randomState: 0 }).fit(data().XTrain);
  const truth = model["truth"](model.space.samples, model.ruleFeatures, model.ruleSets);
  expect(Math.max(...truth.data)).toBeLessThanOrEqual(0.1);
  const rules = model.rules(["speed", "load"]);
  expect(rules.length).toBe(model.detectorCount);
  expect(rules[0]!.startsWith("IF speed in (")).toBe(true);
  expect(rules[0]).toMatch(/^IF speed in \(\S+, \S+\) AND load in \(\S+, \S+\) THEN non-self$/);
});

// -- semi-supervised and online behaviour -----------------------------------

type OnlineDetector = BaseNSA & {
  partialFit(X: Matrix | number[][], y?: ArrayLike<number> | null): OnlineDetector;
};
type OnlineClass = new (params?: { selfRadius?: number; randomState?: number }) => OnlineDetector;

const ONLINE: [string, OnlineClass][] = [
  ["OALFBNSA", OALFBNSA],
  ["OALIDetector", OALIDetector],
];

/** Largest value of an array that may be long. */
function largest(values: ArrayLike<number>): number {
  let best = -Infinity;
  for (let i = 0; i < values.length; i++) if (values[i]! > best) best = values[i]!;
  return best;
}

describe.each(ONLINE)("%s", (_, Class) => {
  test("labelled anomalies are not self", () => {
    // Regression: 0.x added labelled attacks to the normal profile.
    const { XTrain } = data();
    const attacks = new RandomState(0).normalMatrix(20, 2, 0, 0.15);
    const X = Matrix.vstack([XTrain, attacks]);
    const y = [...Array<number>(XTrain.rows).fill(0), ...Array<number>(20).fill(1)];
    const model = new Class({ randomState: 0 }).fit(X, y);
    expect(model.space.samples.rows).toBe(XTrain.rows);
    expect(model.decisionScores.length).toBe(X.rows);
    expect(share(model.isNonself(attacks))).toBeGreaterThan(0.9);
    const scores = model.decisionFunction(XTrain);
    expect(scores.reduce((a, b) => a + b, 0) / scores.length).toBeLessThan(0);
  });

  test("label validation", () => {
    const X = data().XTrain;
    expect(() => new Class().fit(X, [0, 1])).toThrow(/lengths/);
    expect(() => new Class().fit(X, Array<number>(X.rows).fill(2))).toThrow(/0 .self. and 1/);
    expect(() => new Class().fit(X, Array<number>(X.rows).fill(1))).toThrow(/at least one self/);
    expect(() => new Class().fit(X, [0, 1])).toThrow(ValueError);
  });

  test("learns new self", () => {
    const { XTrain } = data();
    const model = new Class({ randomState: 0 }).fit(XTrain);
    const fresh = new RandomState(0).normalMatrix(60, 2, 0, 0.1);
    expect(share(model.isNonself(fresh))).toBeGreaterThan(0.9);
    const radius = model.space.selfRadius;
    const scale = model.scaler.scale.slice();
    expect(model.partialFit(fresh)).toBe(model);
    expect(model.isNonself(fresh).some(Boolean)).toBe(false);
    expect(model.isNonself(XTrain).some(Boolean)).toBe(false);
    expect(model.space.selfRadius).toBe(radius);
    expect(Array.from(model.scaler.scale)).toEqual(Array.from(scale));
    expect(model.decisionScores.length).toBe(XTrain.rows + fresh.rows);
    expect(
      model.isNonself([
        [0.0, 5.0],
        [100.0, 100.0],
      ]),
    ).toEqual([true, true]);
  });

  test("learns self outside the original box", () => {
    const model = new Class({ randomState: 0 }).fit(data().XTrain);
    const fresh = new RandomState(0).normalMatrix(40, 2, 12, 0.1);
    expect(model.isNonself(fresh).every(Boolean)).toBe(true);
    model.partialFit(fresh);
    expect(model.isNonself(fresh).some(Boolean)).toBe(false);
  });

  test("partialFit before fit", () => {
    const { XTrain, XTest } = data();
    const a = new Class({ randomState: 0 }).partialFit(XTrain);
    const b = new Class({ randomState: 0 }).fit(XTrain);
    expect(maxDifference(a.decisionFunction(XTest), b.decisionFunction(XTest))).toBe(0);
  });

  test("confirmed non-self is learned", () => {
    // Feedback flips a point that sits just inside the self margin.
    const { XTrain } = data();
    const model = new Class({ selfRadius: 0.1, randomState: 0 }).fit(XTrain);
    const axis = Array.from({ length: 80 }, (_, i) => -5 + (10 * i) / 79);
    const grid = Matrix.from(axis.flatMap((y) => axis.map((x) => [x, y])));
    const gap = model.space.nearestDistance(model["transform"](grid));
    const flagged = model.isNonself(grid);
    const missed = grid.filterRows(Array.from(gap, (value, i) => !flagged[i] && value > 0.07));
    expect(missed.rows).toBeGreaterThan(0);
    const point = missed.sliceRows(0, 1);
    model.partialFit(point, [1]);
    expect(model.isNonself(point)[0]).toBe(true);
    expect(largest(model.decisionFunction(XTrain))).toBeLessThanOrEqual(1e-9);
  });

  test("partialFit label validation", () => {
    const { XTrain } = data();
    const model = new Class({ randomState: 0 }).fit(XTrain);
    expect(() => model.partialFit(XTrain, [0])).toThrow(/0 or 1/);
  });
});
