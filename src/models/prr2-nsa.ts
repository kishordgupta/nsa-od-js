/** Dual negative selection based on pattern recognition receptors. */

import type { Spheres } from "../base/nsa.js";
import { uniqueRows } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import type { RandomState } from "../core/random.js";
import { kmeans } from "../ml/kmeans.js";
import { sphereMargin, unitVectors, type SelfSpace } from "../space.js";
import { CBNSA, type CBNSAParams } from "./cb-nsa.js";

/** Options of {@link PRR2NSA}: those of {@link CBNSA}. */
export type PRR2NSAParams = CBNSAParams;

/**
 * Dual NSA with antigen-presenting cells (APCs) and T-cells.
 *
 * APC detectors are balls enclosing clusters of self. Anything outside all
 * of them is non-self at once. T-cell detectors are generated inside the
 * APC balls by negative selection, and catch anomalies hiding between self
 * samples. A candidate T-cell must first differ from existing T-cells and
 * then tolerate self, which gives the method its "dual" selection.
 *
 * `clusterCenters` and `clusterRadii` are the APC detectors; the radii
 * include the self radius. `detectors` and `detectorRadii` are the T-cell
 * detectors.
 *
 * Reference: X. Zheng, Y. Zhou and Y. Fang, "The dual negative selection
 * algorithm based on pattern recognition receptor theory and its
 * application in two-class data classification," Journal of Computers,
 * 2013.
 */
export class PRR2NSA extends CBNSA {
  protected override cluster(samples: Matrix, rng: RandomState): Int32Array {
    const nClusters = Math.min(this.params.nClusters, uniqueRows(samples).rows.rows);
    return kmeans(samples, nClusters, rng, { nInit: 5 }).labels;
  }

  protected override generate(space: SelfSpace, rng: RandomState): Spheres {
    const { centers, radii } = this.enclose(space.samples, this.cluster(space.samples, rng));
    const d = space.nFeatures;
    const budget = this.budget;
    this.clusterCenters = centers;
    this.clusterRadii = radii.map((radius) => radius + space.selfRadius);
    const pick = rng.randintArray(budget, 0, centers.rows);
    const depth = rng.uniformArray(budget);
    const directions = unitVectors(rng, budget, d);
    const points = new Matrix(budget, d);
    for (let i = 0; i < budget; i++) {
      const reach = this.clusterRadii[pick[i]!]! * depth[i]! ** (1 / d);
      const center = centers.row(pick[i]!);
      for (let k = 0; k < d; k++) {
        points.data[i * d + k] = center[k]! + reach * directions.data[i * d + k]!;
      }
    }
    return this.mature(space, points);
  }

  protected override setDetectors(centers: Matrix, radii: ArrayLike<number>): void {
    // Compact clusters may leave no room for T-cells. The APC detectors
    // alone are then a valid model.
    this.detectors = centers;
    this.detectorRadii = Float64Array.from(radii);
    this.detectorCount = centers.rows;
  }

  protected override score(Z: Matrix): Float64Array {
    const inside = sphereMargin(Z, this.clusterCenters, this.clusterRadii);
    const out = super.score(Z);
    for (let i = 0; i < out.length; i++) out[i] = Math.max(out[i]!, -inside[i]!);
    return out;
  }
}
