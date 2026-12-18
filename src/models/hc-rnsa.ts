/** NSA refined over a hierarchy of self clusters. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { distancesTo } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link HCRNSA}. */
export interface HCRNSAParams extends SphereParams {
  /** Maximum number of hierarchy levels. @defaultValue 5 */
  nLevels?: number;
}

/**
 * Hierarchical-clustering NSA that works from coarse to fine.
 *
 * The first level covers the box around one large self ball. Each further
 * level halves the ball radius and samples only around the previous level's
 * balls, so detectors are spent near the self region where coarse levels
 * left gaps.
 *
 * Reference: W. Chen, X. Liu, T. Li, Y. Shi, X. Zheng and H. Zhao, "A
 * negative selection algorithm based on hierarchical clustering of self set
 * and its application in anomaly detection," IJCIS, 2011.
 */
export class HCRNSA extends BaseSphereNSA {
  declare readonly params: Required<HCRNSAParams>;

  /**
   * Self balls and detectors at every level, as `[balls, detectors]` pairs.
   * Set by `fit`.
   */
  declare levelSizes: [number, number][];

  constructor(params: HCRNSAParams = {}) {
    super(withDefaults({ nLevels: 5 }, params));
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const { nDetectors } = this.params;
    const d = space.nFeatures;
    const levels = this.hierarchy(space);
    const centers: Float64Array[] = [];
    const radii: number[] = [];
    this.levelSizes = [];
    levels.forEach((balls, depth) => {
      const left = levels.length - depth;
      const quota = Math.floor((nDetectors - centers.length) / left);
      const budget = Math.max(64, Math.floor(this.budget / levels.length));
      let points: Matrix;
      if (depth === 0) {
        points = space.sample(rng, budget);
      } else {
        const parents = levels[depth - 1]!;
        const pick = rng.randintArray(budget, 0, parents.centers.rows);
        const offset = rng.uniformArray(budget * d, -1, 1);
        points = new Matrix(budget, d);
        for (let i = 0; i < budget; i++) {
          const reach = parents.radii[pick[i]!]! + 2 * space.selfRadius;
          const parent = parents.centers.row(pick[i]!);
          for (let k = 0; k < d; k++) {
            points.data[i * d + k] = parent[k]! + reach * offset[i * d + k]!;
          }
        }
        points = space.clip(points);
        if (left === 1) {
          // Coarse balls can block remote space; revisit it.
          points = Matrix.vstack([points, space.sample(rng, budget)]);
        }
      }
      let added = 0;
      for (let i = 0; i < points.rows && added < quota; i++) {
        const point = points.row(i);
        const gap = distancesTo(balls.centers, point);
        let size = Infinity;
        for (let b = 0; b < gap.length; b++) size = Math.min(size, gap[b]! - balls.radii[b]!);
        size -= space.selfRadius;
        if (size <= 0) continue;
        let covered = false;
        for (let j = 0; j < centers.length && !covered; j++) {
          let total = 0;
          for (let k = 0; k < d; k++) total += (centers[j]![k]! - point[k]!) ** 2;
          covered = Math.sqrt(total) <= radii[j]!;
        }
        if (covered) continue;
        centers.push(point.slice());
        radii.push(size);
        added++;
      }
      this.levelSizes.push([balls.centers.rows, added]);
    });
    return { centers: Matrix.from(centers, d), radii: Float64Array.from(radii) };
  }

  /** Enclosing balls of the self groups at every level, coarsest first. */
  protected hierarchy(space: SelfSpace): Spheres[] {
    const samples = space.samples;
    const enclose = (groups: Int32Array[]): Spheres => {
      const centers = new Matrix(groups.length, samples.cols);
      const radii = new Float64Array(groups.length);
      groups.forEach((group, index) => {
        const members = samples.selectRows(group);
        const center = members.columnMean();
        centers.setRow(index, center);
        for (const gap of distancesTo(members, center)) {
          if (gap > radii[index]!) radii[index] = gap;
        }
      });
      return { centers, radii };
    };
    let groups: Int32Array[] = [Int32Array.from({ length: samples.rows }, (_, i) => i)];
    const levels = [enclose(groups)];
    let target = levels[0]!.radii[0]!;
    while (
      levels.length < this.params.nLevels &&
      target > space.selfRadius &&
      groups.length < samples.rows
    ) {
      target /= 2;
      groups = groups.flatMap((group) => HCRNSA.split(samples, group, target));
      levels.push(enclose(groups));
    }
    return levels;
  }

  /** Split `members` into groups within `radius` of their first member. */
  protected static split(samples: Matrix, members: Int32Array, radius: number): Int32Array[] {
    const groups: Int32Array[] = [];
    while (members.length > 0) {
      const gap = distancesTo(samples.selectRows(members), samples.row(members[0]!));
      groups.push(members.filter((_, i) => gap[i]! <= radius));
      members = members.filter((_, i) => gap[i]! > radius);
    }
    return groups;
  }
}
