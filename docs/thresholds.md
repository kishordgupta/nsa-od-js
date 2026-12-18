# Scores and thresholds

`decisionFunction` ranks samples. To raise alarms you also need a cut-off. There are three ways to get one.

| Method                 | Cut-off                               | Use it when                                           |
| ---------------------- | ------------------------------------- | ----------------------------------------------------- |
| `predict(X)`           | `threshold`, set from `contamination` | You want to choose the false alarm rate (recommended) |
| `isNonself(X)`         | 0, meaning a detector matches         | You want the plain negative selection decision        |
| Your own held-out data | You compute it                        | You have normal data to spare and want full control   |

## Choose the false alarm rate with `contamination`

`predict` flags about a `contamination` share of new normal data:

```js
import { VDetector, generateData } from "nsa-od";

const share = (flags) => `${((100 * flags.filter(Boolean).length) / flags.length).toFixed(1)}%`;

const {
  XTrain: XNormal,
  XTest,
  yTest,
} = generateData({ nTrain: 1000, nTest: 1000, randomState: 0 });
const XFit = XNormal.sliceRows(0, 600);
const XUnseen = XNormal.sliceRows(600);

const model = new VDetector({ contamination: 0.05, randomState: 0 }).fit(XFit);

console.log(`False alarms on unseen normal data: ${share(Array.from(model.predict(XUnseen)))}`);
const onAnomalies = Array.from(model.predict(XTest)).filter((_, i) => yTest[i] === 1);
console.log(`Anomalies detected: ${share(onAnomalies)}`);
```

```text
False alarms on unseen normal data: 4.5%
Anomalies detected: 100.0%
```

`contamination` affects only `threshold`, `labels`, `predict` and `predictConfidence`. It never changes the detectors or the scores.

### How the threshold is set

The detectors are built to avoid the training rows, so those rows score lower than new normal data. A threshold placed on their scores is too low, and `predict` would then flag far more than `contamination`.

`fit` therefore splits the training rows into `calibrationFolds` parts (5 by default). For each part it generates the detectors again without that part and scores the part with them. Every training row gets a score from detectors that never saw it, and `threshold` is placed on those scores. They are stored in `decisionScores`.

The detectors you use afterwards are still generated from all rows. `calibrationFolds` does not change them, and it does not change `decisionFunction` or `isNonself`.

### What it costs

`fit` generates the detectors once more for every fold, so with the default it takes about six times longer than with `calibrationFolds: null`. Scoring new data takes the same time either way.

A lower false alarm rate also means fewer anomalies flagged. Raise `contamination` if `predict` misses too many.

The result is slightly cautious: with 5 folds, each part is scored by detectors that saw only 80% of the rows, so `predict` tends to flag a little less than `contamination`. More folds bring it closer and take longer.

Set `calibrationFolds: null` to place the threshold on the training scores. Fitting is then fastest, and `predict` raises more alarms.

### Measured rates

This table shows how much unseen normal data each rule flags. It is the mean over three kinds of data and three seeds, from [`examples/false-alarm-rates.mjs`](https://github.com/kishordgupta/nsa-od-js/blob/main/examples/false-alarm-rates.mjs):

|             | `predict`, 1% | `predict`, 10% | No folds, 1% | No folds, 10% | `isNonself` |
| ----------- | ------------: | -------------: | -----------: | ------------: | ----------: |
| `VDetector` |          1.4% |           8.6% |        25.6% |         25.6% |        2.9% |
| `RNSA`      |          1.5% |           9.5% |         3.2% |         11.5% |        0.6% |
| `GridNSA`   |          1.3% |           9.7% |         1.9% |         10.4% |        0.9% |
| `FtNSA`     |          1.5% |           8.3% |        15.1% |         26.1% |        3.4% |
| `VORNSA`    |          1.0% |           8.4% |        41.6% |         41.6% |        4.8% |
| `RChunkNSA` |          0.6% |           6.4% |        10.7% |         10.7% |       10.7% |

The percentages in the headings are the values of `contamination`. "No folds" means `calibrationFolds: null`.

Over all 43 detectors on the same data (`scripts/measure-false-alarms.mjs`):

| `contamination` | New normal data flagged | With `calibrationFolds: null` |
| --------------: | ----------------------: | ----------------------------: |
|            0.01 |                    1.2% |                         18.0% |
|            0.05 |                    4.3% |                         20.3% |
|            0.10 |                    8.0% |                         22.3% |

A rate as low as 1% needs a few hundred training rows. With fewer, the threshold rests on one or two scores and the rate varies from run to run. Detectors with only a few distinct scores, such as `RChunkNSA`, `BinaryNSA` and `MatrixNSA`, cannot hit every rate and stay below the target.

### Online detectors

`NSSAC`, `OALFBNSA` and `OALIDetector` keep the detectors of every fold and update them in `partialFit`, so the threshold stays valid as they learn. The fitted model is larger for it: it holds one extra copy of the detectors and of most self samples per fold.

## Set the cut-off on your own held-out data

If you keep some normal rows out of training, you can place the cut-off on their scores yourself. This works with any detector and any rule:

```js
const plain = new VDetector({ randomState: 0 }).fit(XFit);

// The 99th percentile of the scores of held-out normal rows.
const held = Array.from(plain.decisionFunction(XUnseen)).sort((a, b) => a - b);
const position = 0.99 * (held.length - 1);
const below = Math.floor(position);
const cutoff = held[below] + (held[below + 1] - held[below]) * (position - below);

const alarms = Array.from(plain.decisionFunction(XTest), (score) => score > cutoff);
console.log(`False alarms: ${share(alarms.filter((_, i) => yTest[i] === 0))}`);
console.log(`Detected:     ${share(alarms.filter((_, i) => yTest[i] === 1))}`);
```

```text
False alarms: 0.2%
Detected:     100.0%
```

The 99th percentile asks for about 1% false alarms. You need a few hundred held-out rows for a rate that low.

## Probabilities and confidence

`predictProba(X)` rescales scores to [0, 1] and returns a matrix with one row per sample: column 0 for normal, column 1 for abnormal. The method `"linear"` uses the range of `decisionScores`, and `"unify"` uses their mean and standard deviation. Both show rank, not a calibrated chance of being an anomaly.

`predictConfidence(X)` estimates how often `predict` would give the same answer if the training data were drawn again.

## Custom threshold rules

`contamination` also accepts an object with an `eval(scores)` method. It receives `decisionScores` and returns 0 or 1 per training row.

```js
const twoSigma = {
  eval(scores) {
    const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
    const std = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / scores.length);
    return scores.map((score) => (score > mean + 2 * std ? 1 : 0));
  },
};

const custom = new VDetector({ contamination: twoSigma, randomState: 0 }).fit(XFit);
console.log(
  "Training rows flagged:",
  custom.labels.reduce((a, b) => a + b, 0),
);
```

```text
Training rows flagged: 13
```
