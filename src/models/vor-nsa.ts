/** NSA with detectors computed from the Voronoi diagram. */

import { BaseSphereNSA, type SphereParams, type Spheres } from "../base/nsa.js";
import { argsort, take, uniqueRows } from "../core/array.js";
import { Matrix } from "../core/matrix.js";
import type { RandomState } from "../core/random.js";
import { voronoiVertices } from "../ml/delaunay.js";
import type { SelfSpace } from "../space.js";

/** Options of {@link VORNSA}. */
export interface VORNSAParams extends SphereParams {
  /**
   * Number of balls to grow. `null` uses `4 * nDetectors`.
   *
   * @defaultValue null
   */
  maxCandidates?: number | null;
}

/**
 * Voronoi-diagram NSA.
 *
 * Detectors are computed, not drawn and discarded. Vertices of the Voronoi
 * diagram of the self samples are the points locally farthest from self, so
 * they are the best places for large detectors. In two and three dimensions
 * the whole diagram is built. In any dimension, further vertices of the
 * diagram clipped to the box are reached by growing a ball from a starting
 * point until self samples or box faces pin it down.
 *
 * The published method also has a MapReduce version for large test sets,
 * which is not implemented.
 *
 * Reference: F. Zhu, W. Chen, H. Yang, T. Li, T. Yang and F. Zhang, "A
 * quick negative selection algorithm for one-class classification in big
 * data era," Mathematical Problems in Engineering, 2017.
 */
export class VORNSA extends BaseSphereNSA {
  declare readonly params: Required<VORNSAParams>;

  protected override get budget(): number {
    return this.params.maxCandidates || 4 * this.params.nDetectors;
  }

  protected generate(space: SelfSpace, rng: RandomState): Spheres {
    const d = space.nFeatures;
    const sites = uniqueRows(space.samples).rows;
    const starts = space.sample(rng, this.budget);
    const vertices: Float64Array[] = [];
    for (let i = 0; i < starts.rows; i++) {
      vertices.push(growBall(starts.row(i), sites, space.low, space.high, rng));
    }
    if ((d === 2 || d === 3) && sites.rows > d + 1) {
      // Collinear or coplanar self gives no vertices: grown balls suffice.
      const points = voronoiVertices(sites);
      for (let i = 0; i < points.rows; i++) {
        const point = points.row(i);
        if (point.every((value, k) => value >= space.low[k]! && value <= space.high[k]!)) {
          vertices.push(point);
        }
      }
    }
    const centers = Matrix.from(vertices, d);
    const radii = space.clearance(centers);
    const order = argsort(radii, true);
    return this.mature(space, centers.selectRows(order), take(radii, order));
  }
}

/**
 * Walk from `point` to a vertex of the box-clipped Voronoi diagram.
 *
 * The walk keeps every touched site equidistant and every touched box face
 * active, and always increases the distance to the touched sites. Each step
 * touches one more site or face, so it ends after at most `d` steps.
 *
 * @param point Starting point.
 * @param sites Distinct sites of the diagram, one per row.
 * @param low Lower corner of the box.
 * @param high Upper corner of the box.
 * @param rng Used when the starting point lies on a site.
 */
export function growBall(
  point: ArrayLike<number>,
  sites: Matrix,
  low: ArrayLike<number>,
  high: ArrayLike<number>,
  rng: RandomState,
): Float64Array {
  const d = point.length;
  const n = sites.rows;
  const tol = 1e-10;
  const x = Float64Array.from(point);
  const squaredGap = (site: number): number => {
    let total = 0;
    for (let k = 0; k < d; k++) total += (sites.data[site * d + k]! - x[k]!) ** 2;
    return total;
  };
  let nearest = 0;
  let nearestGap = Infinity;
  for (let i = 0; i < n; i++) {
    const gap = squaredGap(i);
    if (gap < nearestGap) {
      nearestGap = gap;
      nearest = i;
    }
  }
  const anchor = sites.row(nearest).slice();
  const touched = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    touched[i] = sites.row(i).every((value, k) => value === anchor[k]) ? 1 : 0;
  }
  // Orthonormal rows: directions no longer free.
  const basis: Float64Array[] = [];

  const project = (vector: Float64Array): Float64Array => {
    // Twice, because one Gram-Schmidt pass loses precision.
    for (let pass = 0; pass < 2; pass++) {
      const shadow = new Float64Array(d);
      for (const row of basis) {
        let along = 0;
        for (let k = 0; k < d; k++) along += row[k]! * vector[k]!;
        for (let k = 0; k < d; k++) shadow[k]! += along * row[k]!;
      }
      vector = vector.map((value, k) => value - shadow[k]!);
    }
    return vector;
  };
  const length = (vector: Float64Array): number => {
    let total = 0;
    for (let k = 0; k < d; k++) total += vector[k]! * vector[k]!;
    return Math.sqrt(total);
  };

  while (basis.length < d) {
    let direction = project(x.map((value, k) => value - anchor[k]!));
    if (length(direction) < tol) direction = project(rng.normalArray(d));
    const size = length(direction);
    for (let k = 0; k < d; k++) direction[k]! /= size;

    // The first site the ball would touch, and the first box face.
    let anchorGap = 0;
    for (let k = 0; k < d; k++) anchorGap += (anchor[k]! - x[k]!) ** 2;
    let site = 0;
    let siteStep = Infinity;
    for (let i = 0; i < n; i++) {
      if (touched[i]) continue;
      let slope = 0;
      for (let k = 0; k < d; k++) slope += (sites.data[i * d + k]! - anchor[k]!) * direction[k]!;
      slope *= 2;
      if (!(slope > tol)) continue;
      const step = Math.max(squaredGap(i) - anchorGap, 0) / slope;
      if (step < siteStep) {
        siteStep = step;
        site = i;
      }
    }
    let face = 0;
    let faceStep = Infinity;
    for (let k = 0; k < d; k++) {
      const wall =
        direction[k]! > tol
          ? (high[k]! - x[k]!) / direction[k]!
          : direction[k]! < -tol
            ? (low[k]! - x[k]!) / direction[k]!
            : Infinity;
      if (wall < faceStep) {
        faceStep = wall;
        face = k;
      }
    }

    let row: Float64Array;
    if (siteStep < faceStep) {
      for (let k = 0; k < d; k++) x[k]! += siteStep * direction[k]!;
      touched[site] = 1;
      row = sites.row(site).map((value, k) => value - anchor[k]!);
    } else {
      const step = Math.max(faceStep, 0.0);
      for (let k = 0; k < d; k++) x[k]! += step * direction[k]!;
      x[face] = direction[face]! > 0 ? high[face]! : low[face]!;
      row = new Float64Array(d);
      row[face] = 1;
    }
    const rowSize = length(row);
    row = project(row.map((value) => value / rowSize));
    const left = length(row);
    if (left < tol) break; // Numerically no new constraint: already at a vertex.
    basis.push(row.map((value) => value / left));
  }
  return x.map((value, k) => Math.min(Math.max(value, low[k]!), high[k]!));
}
