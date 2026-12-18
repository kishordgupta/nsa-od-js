// Update a detector with feedback, without retraining.
//
// Run from a checkout:  npm run build && node examples/online-learning.mjs
import { NSSAC, RandomState, generateData } from "nsa-od";

const { XTrain } = generateData({ randomState: 0 });
const model = new NSSAC({ randomState: 0 }).fit(XTrain);

// Normal behaviour moves to a region the detector has never seen.
const fresh = new RandomState(1).normalMatrix(60, 2, 0, 0.1);
const share = (flags) => (100 * flags.filter(Boolean).length) / flags.length;

console.log(
  `New normal data flagged before feedback: ${share(model.isNonself(fresh)).toFixed(0)}%`,
);
model.partialFit(fresh); // "this is normal: stop flagging it"
console.log(
  `New normal data flagged after feedback:  ${share(model.isNonself(fresh)).toFixed(0)}%`,
);

// An analyst confirms an anomaly that sat just inside the normal region.
const confirmed = [[1.2, 1.2]];
console.log(`Confirmed anomaly flagged before: ${model.isNonself(confirmed)[0]}`);
model.partialFit(confirmed, [1]); // 1 marks confirmed non-self
console.log(`Confirmed anomaly flagged after:  ${model.isNonself(confirmed)[0]}`);
console.log(`Training rows now known: ${model.decisionScores.length}`);
