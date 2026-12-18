# Coming from Python

This package is a port of version 1.1.0 of the Python package [`nsa-od`](https://github.com/kishordgupta/nsa-test-lab) (imported as `nsa_test_lab`). It has the same 43 detectors, with the same options and defaults.

## Same data and seed, same scores

`RandomState` produces the same stream of random numbers as NumPy's `numpy.random.RandomState`, and every detector draws from it in the same order as the Python code. A detector fitted here with `randomState: 0` therefore has the same detectors, scores and threshold as one fitted in Python with `random_state=0` on the same data.

The test suite checks this for all 43 detectors against scores saved from Python (`test/parity.test.ts`). They agree to 6 decimal places or better; the difference is rounding in the last bits of a floating-point number.

Two limits:

- **Ties.** A few detectors sort candidates that can have exactly equal values (`ClonalNSA`, `IORNSA`, `ANSA`), or pick the best of several radii whose values tie up to rounding (`ODNSA`). Which one wins then depends on how NumPy sorts and sums on the machine at hand, so Python itself can give different results on different machines. This package follows NumPy on Apple silicon.
- **No seed.** With `randomState: null` every fit is different, as in Python. There is no global seed like `numpy.random.seed`.

## Names

Options, methods and properties use camelCase, and options are passed as one object.

```python
model = VDetector(n_detectors=64, self_radius=0.05, random_state=0)
model.fit(X_train)
scores = model.decision_function(X_test)
```

```ts
const model = new VDetector({ nDetectors: 64, selfRadius: 0.05, randomState: 0 });
model.fit(XTrain);
const scores = model.decisionFunction(XTest);
```

| Python                                                     | JavaScript                                              |
| ---------------------------------------------------------- | ------------------------------------------------------- |
| `decision_function`, `predict_proba`, `predict_confidence` | `decisionFunction`, `predictProba`, `predictConfidence` |
| `fit_predict`, `partial_fit`, `is_nonself`                 | `fitPredict`, `partialFit`, `isNonself`                 |
| `get_params()`, `set_params(a=1)`                          | `getParams()`, `setParams({ a: 1 })`                    |
| `sklearn.base.clone(model)`                                | `model.clone()`                                         |
| `decision_scores_`, `threshold_`, `labels_`                | `decisionScores`, `threshold`, `labels`                 |
| `detectors_`, `detector_radii_`                            | `detectors`, `detectorRadii`                            |
| `n_detectors_`                                             | `detectorCount`                                         |
| `space_`, `scaler_`, `nonself_samples_`                    | `space`, `scaler`, `nonselfSamples`                     |
| `build_model`, `model_info`, `model_names`                 | `buildModel`, `modelInfo`, `modelNames`                 |
| `generate_data`, `evaluate`, `estimate_coverage`           | `generateData`, `evaluate`, `estimateCoverage`          |
| `pickle.dumps(model)`                                      | `JSON.stringify(model)`, then `loadModel(text)`         |
| `None`, `ValueError`, `NotFittedError`                     | `null`, `ValueError`, `NotFittedError`                  |

Other fitted attributes drop the trailing underscore and become camelCase: `coverage_reached_` is `coverageReached`.

## What is different

- **Input.** `fit` and the scoring methods take an array of rows (`number[][]`, or an array of typed arrays) or a `Matrix`. There are no data frames.
- **Output.** Scores are a `Float64Array`, labels a `Uint8Array`, `isNonself` returns `boolean[]`, and `predictProba` returns a `Matrix` with two columns. Detector centers are a `Matrix`; `matrix.toArray()` gives nested arrays.
- **`predict` has no `return_confidence` flag.** Call `predictConfidence` separately.
- **Warnings** go to `console.warn`. `setWarningHandler` redirects them.
- **Saving** uses JSON instead of pickle. Files are not interchangeable between the languages.
- **Options every detector accepts.** `selfRadius`, `samplingMargin`, `randomState` and `calibrationFolds` are accepted by all detectors, also by the few that do not use `selfRadius` (`BinaryNSA`, `RChunkNSA`, `GridNSA`, `MatrixNSA`, `FuzzyNSA`). `RRNSA` and `OptimizedNSA` accept the unused `maxIter` and `maxAge` of `RNSA`.
- **PyOD.** The interface follows PyOD's, but PyOD's utilities are Python only.

## Not ported

- The Tk desktop app (`nsa-gui`) and its CSV loader. `examples/browser` has a small demo page instead.
- The benchmark command (`nsa-benchmark`), which compares with PyOD's detectors, and its data sets.
