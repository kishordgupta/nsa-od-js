# Saving and loading

A fitted detector can be turned into JSON text and restored later, in the same or another process, in Node.js or in a browser.

```ts
import { VDetector, loadModel } from "nsa-od";
import { readFileSync, writeFileSync } from "node:fs";

const model = new VDetector({ randomState: 0 }).fit(XTrain);
writeFileSync("model.json", JSON.stringify(model));

const restored = loadModel<VDetector>(readFileSync("model.json", "utf8"));
restored.predict(XNew);
```

- `JSON.stringify(model)` calls `model.toJSON()`, which returns plain data: the class name, the options, and everything `fit` learned.
- `loadModel` accepts that object or its JSON text and returns a detector of the original class. It gives the same scores, to the last bit.
- Online detectors (`NSSAC`, `OALFBNSA`, `OALIDetector`) can continue with `partialFit` after loading.
- An unfitted detector can be saved too. Only its options are stored.

## Limits

- The file holds the scaled training samples, because scores and online learning need them. Treat it like the training data.
- A `randomState` option that is a `RandomState` object is saved with its current state. A `contamination` option that is a thresholder object cannot be saved.
- The saved object has `formatVersion: 1`. `loadModel` refuses versions it does not know, instead of guessing.
- Detectors saved by the Python package (pickle files) cannot be loaded, and the other way round. Fit again with the same data and seed instead: most detectors then give the same scores in both languages (see "Coming from Python").
- Only load files you trust or wrote yourself. `loadModel` runs no code from the file, but a manipulated file can make a detector give wrong answers.
