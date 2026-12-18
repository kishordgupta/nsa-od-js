/** Objectives shared by the optimisation-based detector generators. */

import { squaredDistance } from "./core/array.js";
import { Matrix } from "./core/matrix.js";
import type { RandomState } from "./core/random.js";
import type { SelfSpace } from "./space.js";

/** `hits[i * nCenters + j]` is 1 when probe `i` is within `radii[j]` of center `j`. */
function covers(probes: Matrix, centers: Matrix, radii: ArrayLike<number>): Uint8Array {
  const n = centers.rows;
  const d = centers.cols;
  const hits = new Uint8Array(probes.rows * n);
  const points = probes.data;
  const data = centers.data;
  for (let j = 0; j < n; j++) {
    const reach = Math.max(radii[j]!, 0);
    const cj = j * d;
    for (let i = 0; i < probes.rows; i++) {
      const pi = i * d;
      let total = 0;
      for (let k = 0; k < d; k++) {
        const gap = points[pi + k]! - data[cj + k]!;
        total += gap * gap;
      }
      if (Math.sqrt(total) <= reach) hits[i * n + j] = 1;
    }
  }
  return hits;
}

/**
 * Share of probes credited to each detector, splitting shared probes.
 *
 * A tiny clearance term orders detectors that cover no probe, which is
 * common in high dimensions.
 */
export function coverageCredit(
  probes: Matrix,
  centers: Matrix,
  radii: ArrayLike<number>,
): Float64Array {
  const n = centers.rows;
  const hits = covers(probes, centers, radii);
  const credit = new Float64Array(n);
  for (let i = 0; i < probes.rows; i++) {
    let count = 0;
    for (let j = 0; j < n; j++) count += hits[i * n + j]!;
    const share = 1 / Math.max(count, 1);
    for (let j = 0; j < n; j++) if (hits[i * n + j]) credit[j]! += share;
  }
  for (let j = 0; j < n; j++) {
    credit[j] = credit[j]! / Math.max(probes.rows, 1) + 1e-3 * Math.tanh(radii[j]!);
  }
  return credit;
}

/**
 * Fitness of each parent and of the child that would replace it.
 *
 * Both values use the population with parent `j` removed, so a child wins
 * only by covering non-self space the other detectors leave open.
 * Non-tolerant positions have negative fitness.
 */
export function compete(
  space: SelfSpace,
  probes: Matrix,
  parents: Matrix,
  children: Matrix,
): { parent: Float64Array; child: Float64Array } {
  const n = parents.rows;
  const rParent = space.clearance(parents);
  const rChild = space.clearance(children);
  const pHits = covers(probes, parents, rParent);
  const cHits = covers(probes, children, rChild);
  for (let j = 0; j < n; j++) {
    if (!(rParent[j]! > 0)) for (let i = 0; i < probes.rows; i++) pHits[i * n + j] = 0;
    if (!(rChild[j]! > 0)) for (let i = 0; i < probes.rows; i++) cHits[i * n + j] = 0;
  }
  const parent = new Float64Array(n);
  const child = new Float64Array(n);
  for (let i = 0; i < probes.rows; i++) {
    let count = 0;
    for (let j = 0; j < n; j++) count += pHits[i * n + j]!;
    for (let j = 0; j < n; j++) {
      const weight = 1 / (1 + count - pHits[i * n + j]!);
      if (pHits[i * n + j]) parent[j]! += weight;
      if (cHits[i * n + j]) child[j]! += weight;
    }
  }
  const finish = (value: Float64Array, radii: Float64Array): Float64Array => {
    for (let j = 0; j < n; j++) {
      const radius = radii[j]!;
      value[j] =
        radius > 0
          ? value[j]! / Math.max(probes.rows, 1) + 1e-3 * Math.tanh(radius)
          : Math.min(radius, 0) - 1;
    }
    return value;
  };
  return { parent: finish(parent, rParent), child: finish(child, rChild) };
}

/**
 * Spread equal-radius detectors apart by simulated annealing.
 *
 * The energy is the Gaussian overlap `sum exp(-d^2 / radius^2)` between
 * detector pairs (Gonzalez et al., 2003). Moves that would touch a self
 * ball are rejected, so tolerance holds throughout. `reheats` restarts the
 * temperature schedule from the best state.
 */
export function anneal(
  space: SelfSpace,
  rng: RandomState,
  centers: Matrix,
  radius: number,
  sweeps: number,
  reheats = 0,
  cooling = 0.9,
): { centers: Matrix; initialEnergy: number; bestEnergy: number } {
  centers = centers.copy();
  const n = centers.rows;
  const d = centers.cols;
  const scale = radius * radius;

  const affinity = (point: ArrayLike<number>, skip: number): number => {
    let total = 0;
    for (let other = 0; other < n; other++) {
      if (other === skip) continue;
      total += Math.exp(-squaredDistance(centers.row(other), point) / scale);
    }
    return total;
  };

  let energy = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      energy += Math.exp(-squaredDistance(centers.row(i), centers.row(j)) / scale);
    }
  }
  const initialEnergy = energy;
  let best = energy;
  let bestCenters = centers.copy();
  for (let cycle = 0; cycle <= reheats; cycle++) {
    let temperature = 1 / (cycle + 1);
    let step = 2 * radius;
    centers = bestCenters.copy();
    energy = best;
    for (let sweep = 0; sweep < sweeps; sweep++) {
      const noise = rng.normalMatrix(n, d, 0, step / Math.sqrt(space.nFeatures));
      for (let i = 0; i < noise.data.length; i++) noise.data[i]! += centers.data[i]!;
      const moves = space.clip(noise);
      const clearance = space.clearance(moves);
      for (let j = 0; j < n; j++) {
        if (!(clearance[j]! >= radius)) continue;
        const delta = affinity(moves.row(j), j) - affinity(centers.row(j), j);
        if (delta <= 0 || rng.uniform() < Math.exp(-delta / temperature)) {
          centers.setRow(j, moves.row(j));
          energy += delta;
          if (energy < best) {
            best = energy;
            bestCenters = centers.copy();
          }
        }
      }
      temperature *= cooling;
      step *= cooling;
    }
  }
  return { centers: bestCenters, initialEnergy, bestEnergy: best };
}
