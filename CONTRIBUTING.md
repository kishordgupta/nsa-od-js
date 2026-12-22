# Contributing

You need Node.js 22 or later.

```bash
git clone https://github.com/kishordgupta/nsa-od-js
cd nsa-od-js
npm install
npm test
npm run lint
npm run typecheck
```

`npm run format` applies the code style (Prettier).

## Layout

- `src/models/` has one file per detector.
- `src/base/` has the base classes: `BaseDetector`, `BaseNSA`, `BaseSphereNSA`, `PopulationNSA`.
- `src/space.ts` and `src/optimize.ts` hold the geometry and the objectives the detectors share.
- `src/core/` has the numeric helpers: matrices, random numbers, statistics.
- `src/ml/` has the helper algorithms some detectors need, such as k-means.
- `test/` has the tests. They run with [Vitest](https://vitest.dev).

## Adding a detector

1. Create `src/models/<name>.ts` with one class. See `docs/extending.md` for the rules. `src/models/v-detector.ts` is a good example.
2. Export it from `src/models/index.ts`.
3. Add a row to `REGISTRY` in `src/factory.ts` and to `docs/algorithms.md`. Use the fidelity `interpretation` unless you worked from the full paper.
4. Add a test of the mechanism to one of the `test/mechanisms*.test.ts` files.

The common tests pick up the class from the registry. They check the estimator contract, degenerate data, saving and loading, that no detector matches self, and that the class is not a copy of another one.

## Staying in step with the Python package

This package is a port of the Python package [`nsa-od`](https://github.com/kishordgupta/nsa-test-lab). `test/parity.test.ts` compares every detector with scores computed by the Python package, which are stored in `test/fixtures/parity/`.

When the Python package changes:

1. Install the new Python version and run `python scripts/parity/make_fixtures.py` (set `PYTHON_VERSION` in that file first).
2. Port the change.
3. Run `npm test`. A detector listed as `close` in `test/fixtures/parity-modes.json` depends on an algorithm whose random draws cannot be reproduced; all others must give the same numbers as Python.

## Documentation

`npm run docs` builds the API reference and the pages in `docs/` into `docs/api/` with [TypeDoc](https://typedoc.org). The build fails on broken links. A push to `main` publishes the site to GitHub Pages.

Describe every option in the options interface of the detector, with a `@defaultValue` tag. A test checks this.

## Releasing

1. Update `version` in `package.json`, `src/version.ts` and `CITATION.cff`, and add the version to `CHANGELOG.md`.
2. Merge to `main` and wait for the checks.
3. Publish a GitHub release tagged `vX.Y.Z`. The `publish` workflow checks the tag, runs the tests, builds the package and uploads it to npm.

The workflow needs the trusted publisher described at the top of `.github/workflows/publish.yml`. It skips publishing when the version is already on npm.
