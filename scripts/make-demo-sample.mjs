// Writes examples/browser/sample.csv, the sample file of the browser demo:
// 300 normal rows on two moons and 30 outliers, some of them close to the moons.
// Usage: npm run build && node scripts/make-demo-sample.mjs
import { writeFileSync } from "node:fs";

import { RandomState, makeMoons } from "../dist/index.js";

const rng = new RandomState(7);
const moons = makeMoons(300, { noise: 0.08, randomState: rng });
const normal = [];
for (let i = 0; i < moons.rows; i++) {
  normal.push([(moons.get(i, 0) - 0.5) * 1.3, (moons.get(i, 1) - 0.25) * 1.3]);
}

// Outliers are uniform in the square, at least 0.2 away from every normal row.
const outliers = [];
while (outliers.length < 30) {
  const point = [rng.uniform(-2.2, 2.2), rng.uniform(-2.2, 2.2)];
  const nearest = Math.min(...normal.map(([x, y]) => Math.hypot(x - point[0], y - point[1])));
  if (nearest >= 0.2) outliers.push(point);
}

const line = ([x, y], label) => `${x.toFixed(4)},${y.toFixed(4)},${label}`;
const rows = [
  "x,y,label",
  ...normal.map((point) => line(point, 0)),
  ...outliers.map((point) => line(point, 1)),
];
writeFileSync(new URL("../examples/browser/sample.csv", import.meta.url), rows.join("\n") + "\n");
console.log(`sample.csv: ${normal.length} normal rows, ${outliers.length} outliers`);
