/** Semi-supervised and online behaviour. */
import { describe, expect, test } from "vitest";
import {
  HNSAIDSA,
  MODEL_CLASSES,
  MODEL_INFO,
  Matrix,
  NSAII,
  NSSAC,
  RandomState,
  VDetector,
  modelNames,
  type BaseNSA,
  type MatrixLike,
} from "../src/index.js";
import { data, maxDifference, share } from "./helpers.js";

const SEMI = modelNames()
  .filter((name) => MODEL_INFO[name]!.semiSupervised)
  .sort();
const ONLINE = modelNames()
  .filter((name) => MODEL_INFO[name]!.online)
  .sort();

type Online = BaseNSA & { partialFit(X: MatrixLike, y?: ArrayLike<number> | null): Online };
const make = (name: string, params: Record<string, unknown> = {}): Online =>
  new MODEL_CLASSES[name]!({ randomState: 0, ...params }) as Online;

function labelled(): { X: Matrix; y: number[]; attacks: Matrix; selfRows: Matrix } {
  const { XTrain } = data();
  const attacks = new RandomState(0).normalMatrix(20, 2, 0, 0.15);
  return {
    X: Matrix.vstack([XTrain, attacks]),
    y: [...new Array<number>(XTrain.rows).fill(0), ...new Array<number>(20).fill(1)],
    attacks,
    selfRows: XTrain,
  };
}

const mean = (values: ArrayLike<number>): number => {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i]!;
  return total / values.length;
};

test("expected groups", () => {
  expect(ONLINE).toEqual(["NSSAC", "OALFBNSA", "OALIDetector"]);
  expect(SEMI).toEqual(["HNSAIDSA", "NSAII", "NSNAD", "NSSAC", "OALFBNSA", "OALIDetector"]);
});

describe.each(SEMI)("semi-supervised: %s", (name) => {
  test("labelled anomalies are not self", () => {
    // Regression: 0.x of the Python package added labelled attacks to the
    // normal profile.
    const { X, y, attacks, selfRows } = labelled();
    const model = make(name).fit(X, y);
    expect(model.usesLabels).toBe(true);
    expect(model.space.samples.rows).toBe(selfRows.rows);
    expect(model.decisionScores).toHaveLength(X.rows);
    expect(share(model.isNonself(attacks))).toBeGreaterThan(0.9);
    expect(mean(model.decisionFunction(selfRows))).toBeLessThan(0);
  });

  test("label validation", () => {
    const X = data().XTrain;
    expect(() => make(name).fit(X, [0, 1])).toThrow(/lengths/);
    expect(() => make(name).fit(X, new Array<number>(X.rows).fill(2))).toThrow(/0 .self. and 1/);
    expect(() => make(name).fit(X, new Array<number>(X.rows).fill(1))).toThrow(/at least one self/);
  });
});

test("unsupervised detectors ignore labels", () => {
  const X = data().XTrain;
  const y = Array.from({ length: X.rows }, (_, i) => (i < 5 ? 1 : 0));
  const a = new VDetector({ randomState: 0 }).fit(X, y).decisionScores;
  const b = new VDetector({ randomState: 0 }).fit(X).decisionScores;
  expect(maxDifference(a, b)).toBe(0);
});

test("known attacks come first", () => {
  const { X, y } = labelled();
  for (const Class of [HNSAIDSA, NSAII]) {
    const model = new Class({ randomState: 0 }).fit(X, y);
    expect(model.nKnownDetectors).toBeGreaterThan(0);
    expect(model.nKnownDetectors).toBeLessThan(model.detectorCount);
  }
});

describe.each(ONLINE)("online: %s", (name) => {
  test("learns new self", () => {
    const { XTrain } = data();
    const model = make(name).fit(XTrain) as Online;
    const fresh = new RandomState(0).normalMatrix(60, 2, 0, 0.1);
    expect(share(model.isNonself(fresh))).toBeGreaterThan(0.9);
    const radius = model.space.selfRadius;
    const scale = Array.from(model.scaler.scale);
    expect(model.partialFit(fresh)).toBe(model);
    expect(model.isNonself(fresh).some(Boolean)).toBe(false);
    expect(model.isNonself(XTrain).some(Boolean)).toBe(false);
    expect(model.space.selfRadius).toBe(radius);
    expect(Array.from(model.scaler.scale)).toEqual(scale);
    expect(model.decisionScores).toHaveLength(XTrain.rows + fresh.rows);
    expect(
      model.isNonself([
        [0.0, 5.0],
        [100.0, 100.0],
      ]),
    ).toEqual([true, true]);
  });

  test("learns self outside the original box", () => {
    const model = make(name).fit(data().XTrain) as Online;
    const fresh = new RandomState(0).normalMatrix(40, 2, 12, 0.1);
    expect(model.isNonself(fresh).every(Boolean)).toBe(true);
    model.partialFit(fresh);
    expect(model.isNonself(fresh).some(Boolean)).toBe(false);
  });

  test("partialFit before fit", () => {
    const { XTrain, XTest } = data();
    const a = make(name).partialFit(XTrain);
    const b = make(name).fit(XTrain);
    expect(maxDifference(a.decisionFunction(XTest), b.decisionFunction(XTest))).toBe(0);
  });

  test("confirmed non-self is learned", () => {
    // Feedback flips a point that sits just inside the self margin.
    const { XTrain } = data();
    const model = make(name, { selfRadius: 0.1 }).fit(XTrain) as Online;
    const axis = Array.from({ length: 80 }, (_, i) => -5 + (10 * i) / 79);
    const grid = axis.flatMap((b) => axis.map((a) => [a, b]));
    const scaled = (model as unknown as { transform(X: MatrixLike): Matrix }).transform(grid);
    const gap = model.space.nearestDistance(scaled);
    const nonself = model.isNonself(grid);
    const missed = grid.filter((_, i) => !nonself[i] && gap[i]! > 0.07);
    expect(missed.length).toBeGreaterThan(0);
    const point = missed.slice(0, 1);
    model.partialFit(point, [1]);
    expect(model.isNonself(point)[0]).toBe(true);
    expect(Math.max(...model.decisionFunction(XTrain))).toBeLessThanOrEqual(1e-9);
  });
});

test("partialFit label validation", () => {
  const model = new NSSAC({ randomState: 0 }).fit(data().XTrain);
  expect(() => model.partialFit(data().XTrain, [0])).toThrow(/0 or 1/);
});
