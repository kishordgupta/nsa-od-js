# Changelog

This project follows [Semantic Versioning](https://semver.org).

## 0.1.2 (2026-12-25)

No changes to the library. This version brings the package page on npm up to
date with the demo.

### Changed

- The [demo page](https://kishordgupta.github.io/nsa-od-js/demo/) reads a CSV
  file, marks its labelled outliers as flagged or missed, and comes with a
  sample file. It has a new look.

## 0.1.1 (2026-12-22)

No changes to the library. This is the first version published by the
release workflow, so it carries npm's provenance statement, which links the
package to the commit and workflow that built it.

## 0.1.0 (2026-12-22)

First release. A TypeScript port of version 1.1.0 of the Python package
[`nsa-od`](https://github.com/kishordgupta/nsa-test-lab).

### Added

- All 43 negative selection detectors of the Python package, with the same
  options, defaults and scores.
- The estimator interface: `fit`, `decisionFunction`, `predict`,
  `predictProba`, `predictConfidence`, `fitPredict`, `isNonself`, and
  `partialFit` on the online detectors.
- `calibrationFolds`, so that `predict` flags about a `contamination` share of
  new normal data.
- `toJSON` and `loadModel` to save and load fitted detectors.
- `buildModel`, `modelInfo` and `modelNames` to pick a detector by name.
- `generateData`, `makeMoons`, `rocAuc`, `averagePrecision` and `evaluate`.
- `RandomState`, a seeded generator that gives the same stream as NumPy's.
- Type declarations, an ES module build and a CommonJS build. No runtime
  dependencies.

### Not ported

- The Tk desktop app and its CSV loader.
- The benchmark command, which compares with PyOD's detectors.
