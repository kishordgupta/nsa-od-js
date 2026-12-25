# nsa-od

Negative selection algorithms (NSA) for anomaly detection in JavaScript and TypeScript, with a scikit-learn / [PyOD](https://github.com/yzhao062/pyod)-style API.

**[Documentation](https://kishordgupta.github.io/nsa-od-js/)**

[![ci](https://github.com/kishordgupta/nsa-od-js/actions/workflows/ci.yml/badge.svg)](https://github.com/kishordgupta/nsa-od-js/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/nsa-od)](https://www.npmjs.com/package/nsa-od)

Negative selection copies how the immune system trains T-cells. It generates detectors at random, throws away those that match normal ("self") data, and uses the rest to recognise anything abnormal. It trains on normal data only.

- 43 detectors, from the 1994 binary algorithm to V-detector, grid, Voronoi, evolutionary, online and fuzzy variants
- One interface: `fit`, `decisionFunction`, `predict`, `predictProba`
- No dependencies. Runs in Node.js and in the browser, with type declarations included
- A port of the Python package [`nsa-od`](https://github.com/kishordgupta/nsa-test-lab): the same data and seed give the same scores in both languages

## Install

```bash
npm install nsa-od
```

It needs Node.js 22 or later, or a current browser. Both `import` and `require` work.

## Use

```js
import { VDetector, evaluate, generateData } from "nsa-od";

const { XTrain, XTest, yTest } = generateData({ randomState: 42 }); // XTrain is normal

const model = new VDetector({ randomState: 42 });
model.fit(XTrain);

const alarms = model.isNonself(XTest); // true where a detector matches
const scores = model.decisionFunction(XTest); // higher is more abnormal
const labels = model.predict(XTest); // 1 is an outlier
console.log(evaluate(yTest, scores).rocAuc);
```

```text
1
```

Data is an array of rows, such as `[[0.1, 2.3], [0.4, 1.9]]`. A fitted model has `decisionScores`, `threshold` and `labels` for the training data. There are two ways to raise an alarm:

- `predict(X)` flags about a `contamination` share of new normal data, so `new VDetector({ contamination: 0.01 })` aims at 1% false alarms.
- `isNonself(X)` is the native NSA decision: does any detector match?

To keep that promise, `fit` scores each training row with detectors that were generated without it (`calibrationFolds: 5`). This makes fitting about six times slower. `calibrationFolds: null` skips it, which is faster but raises more false alarms. [Scores and thresholds](https://kishordgupta.github.io/nsa-od-js/documents/thresholds.html) has measurements.

Every row given to `fit` counts as normal. If your training data contains anomalies, remove them, or use `ORNSA`, which sets isolated rows aside.

### Pick a detector by name

```js
import { buildModel, modelInfo, modelNames } from "nsa-od";

console.log(modelNames().length);
console.log(modelInfo("VORNSA").summary);
const byName = buildModel("VORNSA", { nDetectors: 64 });
```

```text
43
Detectors at Voronoi vertices of the self set
```

### Learn from feedback

`NSSAC`, `OALFBNSA` and `OALIDetector` can be updated without retraining:

```ts
const model = new NSSAC().fit(XTrain);
model.partialFit(XNewNormal); // stop flagging this
model.partialFit(XConfirmed, [1, 1, 1, 1, 1]); // start flagging this
```

### Use known attacks

`HNSAIDSA`, `NSAII`, `NSNAD` and the online detectors accept `fit(X, y)`, where 1 marks a known anomaly.

### Save and load

```ts
const text = JSON.stringify(model);
const restored = loadModel(text); // same class, same scores
```

### In the browser

```html
<script type="module">
  import { VDetector } from "https://esm.sh/nsa-od";
</script>
```

The [demo page](https://kishordgupta.github.io/nsa-od-js/demo/) draws what each detector flags, using the package from npm. It has built-in data, and it reads a CSV file of your own: two numeric columns and an optional `label` column that marks outliers with 1. A [sample file](https://kishordgupta.github.io/nsa-od-js/demo/sample.csv) with 300 normal rows and 30 outliers is one click away. `npm run demo` serves the page from a checkout with the local build.

## Which detector?

| Situation                          | Try                                                                                                    |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------ |
| First attempt, few features        | `VDetector`                                                                                            |
| More than about 10 features        | `RChunkNSA`, `FtNSA`                                                                                   |
| Training data may contain outliers | `ORNSA`                                                                                                |
| Some known anomalies               | `NSNAD`, `HNSAIDSA`                                                                                    |
| Normal behaviour changes over time | `NSSAC`, `OALFBNSA`                                                                                    |
| Too many false alarms              | A smaller `contamination` with `predict`, a larger `selfRadius`, or `new MNSA({ costimulation: 1.0 })` |
| You must explain decisions         | `FuzzyNSA` (`model.rules()`)                                                                           |
| Same result every run, no seed     | `FBNSA`                                                                                                |
| Binary or categorical codes        | `RChunkNSA`, `BinaryNSA`                                                                               |

The [algorithm table](https://kishordgupta.github.io/nsa-od-js/documents/algorithms.html) lists every detector with its mechanism and source. It also says how close each class is to its paper: many papers were only available to us as abstracts, and those classes are marked `interpretation`.

## Limits

- Covering space with detectors gets exponentially harder as features are added. Beyond roughly 10 features, reduce dimensions first, or compare with a nearest-neighbour detector.
- Detectors use distances on features scaled to [0, 1]. Irrelevant features hurt, so drop them.
- On real data a nearest-neighbour baseline is hard to beat. The Python package's README has a comparison on three data sets.
- Speed is close to the Python package for a few thousand training rows. Very large training sets with many features are much slower, because JavaScript has no optimised linear algebra library underneath: fitting `VDetector` on 20,000 rows with 20 features took about 8 seconds, against 0.1 seconds in Python.

## Coming from Python

Names are camelCase and options are passed as one object: `VDetector(n_detectors=64)` becomes `new VDetector({ nDetectors: 64 })`. [Coming from Python](https://kishordgupta.github.io/nsa-od-js/documents/python.html) lists the differences.

## Cite

```bibtex
@article{gupta2022negative,
  title   = {Negative Selection Algorithm Research and Applications in the Last Decade: A Review},
  author  = {Gupta, Kishor Datta and Dasgupta, Dipankar},
  journal = {IEEE Transactions on Artificial Intelligence},
  volume  = {3}, number = {2}, pages = {110--128}, year = {2022},
  doi     = {10.1109/TAI.2021.3114661}
}
```

BSD 2-Clause License.
