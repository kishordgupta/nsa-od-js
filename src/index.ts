/**
 * Negative selection algorithms for anomaly detection, with a
 * scikit-learn / PyOD-style API.
 *
 * @example
 * ```ts
 * import { VDetector, generateData, rocAuc } from "nsa-od";
 *
 * const { XTrain, XTest, yTest } = generateData({ randomState: 0 });
 * const model = new VDetector({ randomState: 0 }).fit(XTrain);
 * const scores = model.decisionFunction(XTest);
 * console.log(rocAuc(yTest, scores));
 * ```
 *
 * @packageDocumentation
 */

export * from "./models/index.js";

export { BaseDetector, type DetectorParams, type Thresholder } from "./base/detector.js";
export {
  BaseNSA,
  BaseSphereNSA,
  type NSAParams,
  type SphereParams,
  type Spheres,
} from "./base/nsa.js";
export { PopulationNSA, type PopulationParams } from "./base/population.js";

export {
  MODEL_CLASSES,
  MODEL_INFO,
  buildModel,
  modelInfo,
  modelName,
  modelNames,
  parameterNames,
  type ModelClass,
  type ModelInfo,
} from "./factory.js";
export { loadModel, type SavedModel } from "./serialize.js";
export { registerModel, type RegisteredClass } from "./core/registry.js";
export type { DiagGaussianMixture, FullGaussianMixture, GaussianMixture } from "./ml/gmm.js";

export {
  SelfSpace,
  estimateCoverage,
  type CoverageTarget,
  greedyCover,
  selectUncovered,
  sphereMargin,
  unitVectors,
} from "./space.js";
export { anneal, compete, coverageCredit } from "./optimize.js";
export {
  averagePrecision,
  evaluate,
  generateData,
  makeMoons,
  rocAuc,
  type GenerateDataOptions,
  type GeneratedData,
  type MakeMoonsOptions,
} from "./data.js";

export { Matrix, checkArray, type MatrixLike } from "./core/matrix.js";
export {
  RandomState,
  checkRandomState,
  type RandomSeed,
  type RandomStateSnapshot,
} from "./core/random.js";
export type { MinMaxScaler } from "./core/scaler.js";
export type { Neighbors } from "./core/neighbors.js";
export { NotFittedError, ValueError } from "./core/errors.js";
export { setWarningHandler, type WarningHandler } from "./core/warnings.js";
export { withDefaults } from "./core/params.js";
export { VERSION } from "./version.js";
