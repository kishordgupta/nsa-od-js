/**
 * Compares every detector with the Python package it was ported from.
 *
 * `test/fixtures/parity` holds scores computed by the Python package
 * (written by `scripts/parity/make_fixtures.py`). A detector is checked in
 * one of two modes, listed in `test/fixtures/parity-modes.json`:
 *
 * - `exact` (default): the scores are the same numbers.
 * - `close`: the detector depends on an algorithm of scikit-learn or SciPy
 *   whose random draws cannot be reproduced, so only the quality of the
 *   result is compared.
 *
 * Set the environment variable `PARITY_MODE` to `exact` or `close` to force
 * one mode for all detectors.
 */
import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, test } from "vitest";
import type { BaseNSA } from "../src/base/nsa.js";
import { registerModel } from "../src/core/registry.js";
import { rocAuc } from "../src/data.js";
import { loadModel } from "../src/serialize.js";

type Outputs = {
  scores: number[];
  train_scores: number[];
  threshold: number;
  auc: number;
  false_alarm: number;
  detected: number;
  n_detectors?: number;
};
type Case = {
  data: string;
  labelled: boolean;
  params: Record<string, unknown>;
  fit: Outputs;
  partial_fit?: Outputs;
};
type Data = Record<
  string,
  {
    X_train: number[][];
    X_test: number[][];
    y_test: number[];
    X_known: number[][];
    X_more: number[][];
  }
>;
type Detector = BaseNSA & {
  detectorCount?: number;
  partialFit?: (X: number[][], y?: number[] | null) => unknown;
};

const dir = new URL("./fixtures/parity/", import.meta.url);
const data = JSON.parse(readFileSync(new URL("data.json", dir), "utf8")) as Data;
const modes = JSON.parse(
  readFileSync(new URL("./fixtures/parity-modes.json", import.meta.url), "utf8"),
) as Record<string, "exact" | "close">;
const forced = process.env.PARITY_MODE as "exact" | "close" | undefined;

const modules = import.meta.glob<Record<string, unknown>>("../src/models/*.ts", { eager: true });
const classes = new Map<string, new (params: object) => Detector>();
for (const module of Object.values(modules)) {
  for (const [name, value] of Object.entries(module)) {
    if (typeof value === "function") classes.set(name, value as new (params: object) => Detector);
  }
}

const camel = (name: string): string =>
  name.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());

function maxDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i]! - b[i]!));
  return worst;
}

function check(
  model: Detector,
  expected: Outputs,
  mode: "exact" | "close",
  yTest: number[],
  XTest: number[][],
): void {
  const scores = model.decisionFunction(XTest);
  const labels = model.predict(XTest);
  expect(Array.from(scores).every(Number.isFinite)).toBe(true);
  if (mode === "exact") {
    expect(maxDifference(scores, expected.scores)).toBeLessThan(1e-6);
    expect(maxDifference(model.decisionScores, expected.train_scores)).toBeLessThan(1e-6);
    expect(Math.abs(model.threshold - expected.threshold)).toBeLessThan(1e-6);
    if (expected.n_detectors !== undefined) expect(model.detectorCount).toBe(expected.n_detectors);
    return;
  }
  const normal = labels.filter((_, i) => yTest[i] === 0);
  const outliers = labels.filter((_, i) => yTest[i] === 1);
  const share = (values: Uint8Array): number => values.reduce((a, b) => a + b, 0) / values.length;
  expect(Math.abs(rocAuc(yTest, scores) - expected.auc)).toBeLessThan(0.05);
  expect(Math.abs(share(normal) - expected.false_alarm)).toBeLessThan(0.12);
  expect(Math.abs(share(outliers) - expected.detected)).toBeLessThan(0.15);
}

const files = readdirSync(dir).filter((file) => file.endsWith(".json") && file !== "data.json");

describe.each(files.map((file) => file.replace(".json", "")))("%s", (name) => {
  const Class = classes.get(name);
  const fixture = JSON.parse(readFileSync(new URL(`${name}.json`, dir), "utf8")) as {
    cases: Case[];
  };
  const mode = forced ?? modes[name] ?? "exact";

  test
    .skipIf(Class === undefined)
    .each(
      fixture.cases.map((item) => [
        `${item.data}${item.labelled ? " labelled" : ""} folds=${String(item.params.calibration_folds)}`,
        item,
      ]),
    )(`matches Python (${mode}): %s`, (_, item) => {
    registerModel(name, Class!);
    const set = data[item.data]!;
    const params = Object.fromEntries(Object.entries(item.params).map(([k, v]) => [camel(k), v]));
    const model = new Class!(params);
    const X = item.labelled ? [...set.X_train, ...set.X_known] : set.X_train;
    const y = item.labelled ? [...set.X_train.map(() => 0), ...set.X_known.map(() => 1)] : null;
    model.fit(X, y);
    check(model, item.fit, mode, set.y_test, set.X_test);

    // A saved and reloaded detector gives the same scores.
    const restored = loadModel<Detector>(JSON.parse(JSON.stringify(model)));
    expect(
      maxDifference(restored.decisionFunction(set.X_test), model.decisionFunction(set.X_test)),
    ).toBe(0);
    expect(restored.threshold).toBe(model.threshold);

    if (item.partial_fit) {
      const XNew = [...set.X_more, ...set.X_known.slice(0, 4)];
      const yNew = [...set.X_more.map(() => 0), 1, 1, 1, 1];
      for (const target of [model, restored]) {
        target.partialFit!(XNew, item.labelled ? yNew : null);
        check(target, item.partial_fit, mode, set.y_test, set.X_test);
      }
    }
  });
});
