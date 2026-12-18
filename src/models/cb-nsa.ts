/** NSA with a hierarchically clustered self set. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { distancesTo, uniqueRows } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { agglomerative } from "../ml/agglomerative.js";
import { kmeans } from "../ml/kmeans.js";
import type { SelfSpace } from "../space.js";

// Agglomerative clustering needs memory quadratic in the number of rows.
const MAX_AGGLOMERATIVE = 2000;

/** Options of {@link CBNSA}. */
export interface CBNSAParams extends SphereParams {
  /**
   * Number of self clusters. Fewer clusters are faster but protect more
   * empty space.
   *
   * @defaultValue 12
   */
  nClusters?: number;
}

/**
 * Clustering-based NSA.
 *
 * The self set is clustered hierarchically, and each cluster is replaced by
 * its enclosing ball. Candidates are checked against a handful of balls
 * instead of every self sample. Detectors stay tolerant of all self samples
 * because the balls contain them.
 *
 * Reference: W. Chen, T. Li, X. Liu and B. Zhang, "A negative selection
 * algorithm based on hierarchical clustering of self set," Science China
 * Information Sciences, 2013.
 */
export class CBNSA extends BaseSphereNSA {
  declare readonly params: Required<CBNSAParams>;

  /** Centers of the enclosing balls of the self clusters. Set by `fit`. */
  declare clusterCenters: Matrix;
  /** Radii of the enclosing balls of the self clusters. Set by `fit`. */
  declare clusterRadii: Float64Array;

  constructor(params: CBNSAParams = {}) {
    super(withDefaults({ nClusters: 12 }, params));
  }

  /** Cluster of each self sample. */
  protected cluster(samples: Matrix, rng: RandomState): Int32Array {
    const nUnique = uniqueRows(samples).rows.rows;
    const nClusters = Math.min(this.params.nClusters, nUnique);
    if (nClusters === samples.rows || nClusters < 2) {
      return Int32Array.from({ length: samples.rows }, (_, i) => i % Math.max(nClusters, 1));
    }
    if (samples.rows <= MAX_AGGLOMERATIVE) return agglomerative(samples, nClusters);
    // Merge micro-clusters instead of rows for large self sets.
    const micro = kmeans(samples, Math.min(Math.floor(MAX_AGGLOMERATIVE / 4), nUnique), rng, {
      nInit: 1,
    });
    const merged = agglomerative(micro.centers, nClusters);
    return micro.labels.map((label) => merged[label]!);
  }

  /** Smallest ball around the mean of each cluster that holds its members. */
  protected enclose(samples: Matrix, labels: Int32Array): Spheres {
    const names = Array.from(new Set(labels)).sort((a, b) => a - b);
    const centers = new Matrix(names.length, samples.cols);
    const radii = new Float64Array(names.length);
    names.forEach((name, index) => {
      const members = samples.filterRows(Array.from(labels, (label) => label === name));
      const center = members.columnMean();
      centers.setRow(index, center);
      for (const gap of distancesTo(members, center)) {
        if (gap > radii[index]!) radii[index] = gap;
      }
    });
    return { centers, radii };
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const balls = this.enclose(space.samples, this.cluster(space.samples, rng));
    this.clusterCenters = balls.centers;
    this.clusterRadii = balls.radii;
    const points = space.sample(rng, this.budget);
    const radii = new Float64Array(points.rows);
    for (let i = 0; i < points.rows; i++) {
      const gap = distancesTo(balls.centers, points.row(i));
      let nearest = Infinity;
      for (let j = 0; j < gap.length; j++) nearest = Math.min(nearest, gap[j]! - balls.radii[j]!);
      radii[i] = nearest - space.selfRadius;
    }
    return this.mature(space, points, radii);
  }
}
