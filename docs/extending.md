# Writing your own detector

A detector is a class that extends one of the base classes. The base class validates the input, scales the features to [0, 1], sets the threshold and provides `predict`, `predictProba`, `toJSON` and the rest of the interface. You write only how detectors are generated.

## Spherical detectors

Extend `BaseSphereNSA` and implement `generate(space, rng)`. It returns the centers and radii of the detectors.

```ts
import {
  BaseSphereNSA,
  registerModel,
  type RandomState,
  type SelfSpace,
  type Spheres,
} from "nsa-od";

/** Tries the candidates with the most room first. */
export class LargestFirstNSA extends BaseSphereNSA {
  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const candidates = space.sample(rng, this.budget);
    const radii = space.clearance(candidates);
    const order = Array.from(radii.keys()).sort((a, b) => radii[b] - radii[a]);
    return this.mature(
      space,
      candidates.selectRows(order),
      Float64Array.from(order, (i) => radii[i]),
    );
  }
}

registerModel("LargestFirstNSA", LargestFirstNSA);
```

- `space` is a `SelfSpace`: the scaled self samples, the self radius and the box that detectors live in. `space.sample(rng, n)` draws points from the box, and `space.clearance(points)` gives the largest radius at each point that stays out of every self ball.
- `this.mature(space, centers, radii)` goes through the candidates in order. It drops those without room and those whose center an earlier detector already covers, and stops at `nDetectors`.
- `this.budget` is the number of candidates to try (`maxCandidates`).
- Draw every random number from `rng`. Then `randomState` makes the detector reproducible, and the threshold can be set correctly (see below).
- `registerModel` lets `toJSON` and `loadModel` save and load the class.

In plain JavaScript the class is the same without the type annotations.

## Options

Declare the options in an interface, and pass their defaults to the parent with `withDefaults`. Read them from `this.params`.

```ts
import { BaseSphereNSA, withDefaults, type SphereParams } from "nsa-od";

export interface ShellParams extends SphereParams {
  /** Smallest radius a detector may have. @defaultValue 0.02 */
  minRadius?: number;
}

export class ShellNSA extends BaseSphereNSA {
  declare readonly params: Required<ShellParams>;

  constructor(params: ShellParams = {}) {
    super(withDefaults({ minRadius: 0.02 }, params));
  }
  // generate(...) reads this.params.minRadius
}
```

## Other shapes

Extend `BaseNSA` and implement two methods:

- `fitDetectors(space, rng)` generates the detectors and stores them on `this`.
- `score(Z)` returns one number per row of the scaled points `Z`. It is positive where a detector matches, and should grow with the distance into the detector.

## Rules

1. **Everything `fitDetectors` stores on `this` is fitted state.** `fit` deletes all of it before it starts, and `toJSON` saves all of it. Declare such properties with `declare` (for example `declare cells: Matrix;`) and give them no initial value. Keep to numbers, strings, booleans, arrays, plain objects, typed arrays, `Matrix`, `Map` and `Set`, so that the detector can be saved.
2. **Do not store options on `this`.** They live in `this.params`.
3. **Throw `ValueError` when no detector can be generated.** `fit` generates the detectors once more for each calibration fold. If a fold throws `ValueError`, `fit` falls back to the training scores and warns. Any other error is passed on.
4. **A score may not depend on the other rows of the batch.**

## Check your detector

The test suite of this package checks every registered detector against the same contract. The most useful checks to copy are:

```ts
const model = new LargestFirstNSA({ randomState: 0 }).fit(XTrain);

// No detector matches a training sample.
console.assert(Math.max(...model.decisionFunction(XTrain)) <= 1e-9);

// A saved detector gives the same scores.
const restored = loadModel(JSON.stringify(model));
console.assert(restored.decisionFunction(XTest).join() === model.decisionFunction(XTest).join());
```
