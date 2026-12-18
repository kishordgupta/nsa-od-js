/**
 * The reference values were computed with scikit-learn 1.10.0:
 * `GaussianMixture(k, covariance_type=..., reg_covar=..., random_state=0)`
 * on the data that `sample()` builds. Components are compared in the order
 * of the first coordinate of their means.
 */
import { describe, expect, test } from "vitest";
import { argsort } from "../../src/core/array.js";
import { ValueError } from "../../src/core/errors.js";
import { Matrix } from "../../src/core/matrix.js";
import { RandomState } from "../../src/core/random.js";
import {
  gaussianMixture,
  mixtureBic,
  mixtureLogLikelihood,
  mixturePredict,
  type GaussianMixture,
} from "../../src/ml/gmm.js";

/** Three skewed clusters of 60 points. */
function sample(): Matrix {
  const z = new RandomState(0).normalMatrix(180, 2);
  const centers = [
    [0, 0],
    [3, 1],
    [1, 4],
  ];
  const shapes = [
    [1.0, 0.0, 0.6, 0.5],
    [0.5, 0.0, 0.0, 1.2],
    [0.8, 0.0, -0.5, 0.6],
  ];
  const X = new Matrix(180, 2);
  for (let i = 0; i < 180; i++) {
    const [a, b] = [z.get(i, 0), z.get(i, 1)];
    const s = shapes[i % 3]!;
    X.setRow(i, [
      a * s[0]! + b * s[2]! + centers[i % 3]![0]!,
      a * s[1]! + b * s[3]! + centers[i % 3]![1]!,
    ]);
  }
  return X;
}

/** Components in the order of the first coordinate of their means. */
function ordered(model: GaussianMixture): {
  weights: number[];
  means: number[];
  covariances: number[];
} {
  const order = Array.from(argsort(model.means.column(0)));
  return {
    weights: order.map((c) => model.weights[c]!),
    means: order.flatMap((c) => Array.from(model.means.row(c))),
    covariances: order.flatMap((c) =>
      Array.from(
        model.covarianceType === "full" ? model.covariances[c]!.data : model.covariances.row(c),
      ),
    ),
  };
}

function expectClose(actual: ArrayLike<number>, expected: number[], tolerance = 1e-8): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) {
    expect(Math.abs(actual[i]! - expected[i]!)).toBeLessThan(tolerance);
  }
}

describe("gaussianMixture", () => {
  test("data is the same as in Python", () => {
    const X = sample();
    expectClose(X.row(0), [2.004146670988, 0.200078604184]);
    expectClose(X.row(1), [3.489368992053, 3.689071839042]);
  });

  test("full covariances match scikit-learn", () => {
    const X = sample();
    const model = gaussianMixture(X, 3, new RandomState(0), { regCovar: 1e-4 });
    expect(model.covarianceType).toBe("full");
    expect(model.converged).toBe(true);
    expect(model.nIter).toBe(4);
    expect(Math.abs(model.lowerBound - -3.0934177095797444)).toBeLessThan(1e-9);
    const { weights, means, covariances } = ordered(model);
    expectClose(weights, [0.3000646153, 0.358388753294, 0.341546631405]);
    expectClose(
      means,
      [
        -0.177296174995, 0.02841624671, 1.097635437284, 3.925579672797, 2.872203682941,
        0.842168925161,
      ],
    );
    expectClose(
      covariances,
      [
        0.945599459581, 0.188833396652, 0.188833396652, 0.261887055686, 0.995142278904,
        -0.363416828658, -0.363416828658, 0.307741510852, 0.259720169394, 0.066344043836,
        0.066344043836, 1.015915384428,
      ],
    );
    expect(Math.abs(mixtureBic(model, X) - 1201.7491046482958)).toBeLessThan(1e-6);
    expectClose(
      mixtureLogLikelihood(model, X.sliceRows(0, 4)),
      [-3.504194446705, -5.574070030403, -3.686216294572, -3.049159909171],
    );
    const counts = [0, 0, 0];
    const rank = argsort(argsort(model.means.column(0)));
    for (const label of mixturePredict(model, X)) counts[rank[label]!]!++;
    expect(counts).toEqual([54, 66, 60]);
  });

  test("diagonal covariances match scikit-learn", () => {
    const X = sample();
    const model = gaussianMixture(X, 3, new RandomState(0), {
      covarianceType: "diag",
      regCovar: 1e-4,
    });
    expect(model.covarianceType).toBe("diag");
    expect(model.converged).toBe(true);
    expect(model.nIter).toBe(8);
    expect(Math.abs(model.lowerBound - -3.1928114106066596)).toBeLessThan(1e-9);
    const { weights, means, covariances } = ordered(model);
    expectClose(weights, [0.301084665238, 0.319282140201, 0.379633194561]);
    expectClose(
      means,
      [
        -0.172217228065, 0.019191453134, 0.893773691441, 4.01017143922, 2.865021776275,
        1.098154504232,
      ],
    );
    expectClose(
      covariances,
      [
        0.950127349568, 0.258879078769, 0.709614155307, 0.265571696863, 0.250617088683,
        1.438184175528,
      ],
    );
    expect(Math.abs(mixtureBic(model, X) - 1221.971908730812)).toBeLessThan(1e-6);
    expectClose(
      mixtureLogLikelihood(model, X.sliceRows(0, 4)),
      [-3.695568682553, -5.236567863149, -4.020293298082, -2.913883375657],
    );
    const counts = [0, 0, 0];
    const rank = argsort(argsort(model.means.column(0)));
    for (const label of mixturePredict(model, X)) counts[rank[label]!]!++;
    expect(counts).toEqual([53, 56, 71]);
  });

  test("one component is the mean and covariance of the data", () => {
    const X = sample();
    const model = gaussianMixture(X, 1, new RandomState(0));
    expect(model.nIter).toBe(2);
    expectClose(model.weights, [1]);
    expectClose(model.means.data, [1.321171380013, 1.703050274492]);
    if (model.covarianceType !== "full") throw new Error("expected full covariances");
    expectClose(
      model.covariances[0]!.data,
      [2.242330104985, 0.067950118376, 0.067950118376, 3.400694788873],
    );
    expect(Math.abs(mixtureBic(model, X) - 1413.1605280879915)).toBeLessThan(1e-6);
  });

  test("BIC is lowest at the true number of components", () => {
    const X = sample();
    const bic = [1, 2, 3, 4, 5].map((k) =>
      mixtureBic(gaussianMixture(X, k, new RandomState(0), { regCovar: 1e-4 }), X),
    );
    expect(bic.indexOf(Math.min(...bic))).toBe(2);
    expect(Math.abs(bic[0]! - 1413.1605283452257)).toBeLessThan(1e-6);
    expect(Math.abs(bic[2]! - 1201.7491046482958)).toBeLessThan(1e-6);
  });

  test("the result is plain data", () => {
    const model = gaussianMixture(sample(), 2, new RandomState(0));
    expect(Object.getPrototypeOf(model)).toBe(Object.prototype);
    let total = 0;
    for (const weight of model.weights) total += weight;
    expect(Math.abs(total - 1)).toBeLessThan(1e-12);
  });

  test("invalid arguments raise", () => {
    const X = sample();
    const rng = new RandomState(0);
    expect(() => gaussianMixture(X, 0, rng)).toThrow(ValueError);
    expect(() => gaussianMixture(X, 181, rng)).toThrow(ValueError);
    expect(() => gaussianMixture(X, 2.5, rng)).toThrow(ValueError);
    expect(() => gaussianMixture(X, 2, rng, { covarianceType: "tied" as "full" })).toThrow(
      /covarianceType/,
    );
    expect(() => gaussianMixture(X, 2, rng, { regCovar: -1 })).toThrow(/regCovar/);
  });
});
