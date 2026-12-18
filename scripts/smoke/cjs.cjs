// Checks the published package from CommonJS.
const assert = require("node:assert/strict");
const { RNSA, buildModel, generateData } = require("nsa-od");

const { XTrain, XTest } = generateData({ randomState: 0 });
assert.equal(new RNSA({ randomState: 0 }).fit(XTrain).predict(XTest).length, 200);
assert.equal(buildModel("GridNSA").constructor.name, "GridNSA");
console.log("CommonJS require works");
