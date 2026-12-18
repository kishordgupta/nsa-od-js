// Checks that the published type declarations resolve and are usable.
import { VDetector, type Matrix, type VDetectorParams } from "nsa-od";

const params: VDetectorParams = { nDetectors: 64, targetCoverage: 0.95, randomState: 0 };
const model = new VDetector(params);
const fitted: VDetector = model.fit([
  [0, 0],
  [1, 1],
]);
const scores: Float64Array = fitted.decisionFunction([[0.5, 0.5]]);
const labels: Uint8Array = fitted.predict([[0.5, 0.5]]);
const centers: Matrix = fitted.detectors;
export { scores, labels, centers };
