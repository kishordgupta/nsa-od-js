/** NSA with detectors of several shapes. */

import { BaseNSA, type NSAParams } from "../base/nsa.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { withDefaults } from "../core/params.js";
import type { RandomState } from "../core/random.js";
import { sphereMargin, type SelfSpace } from "../space.js";

/** Shape of a detector of {@link MultiShapeNSA}. */
export type DetectorShape = "sphere" | "box" | "ellipsoid";

const KNOWN_SHAPES: readonly DetectorShape[] = ["sphere", "box", "ellipsoid"];

/** Options of {@link MultiShapeNSA}. */
export interface MultiShapeNSAParams extends NSAParams {
  /**
   * Maximum number of detectors over all shapes.
   *
   * @defaultValue 128
   */
  nDetectors?: number;
  /**
   * Shapes to use.
   *
   * @defaultValue ["sphere", "box", "ellipsoid"]
   */
  shapes?: readonly DetectorShape[];
  /**
   * Aspect ratio of the ellipsoids, which are elongated along the nearby
   * self boundary.
   *
   * @defaultValue 3.0
   */
  stretch?: number;
  /**
   * Budget of candidate detectors. `null` uses `max(500, 4 * nDetectors)`.
   *
   * @defaultValue null
   */
  maxCandidates?: number | null;
}

/** Spherical detectors of {@link MultiShapeNSA}. */
export interface SphereDetectors {
  /** Centers, one per row. */
  centers: Matrix;
  radii: Float64Array;
}

/** Box detectors of {@link MultiShapeNSA}. */
export interface BoxDetectors {
  /** Lower corners, one per row. */
  lower: Matrix;
  /** Upper corners, one per row. */
  upper: Matrix;
}

/** Ellipsoidal detectors of {@link MultiShapeNSA}. */
export interface EllipsoidDetectors {
  /** Centers, one per row. */
  centers: Matrix;
  /** Short-axis directions, one per row. */
  normals: Matrix;
  /** Short radii. */
  radii: Float64Array;
}

/**
 * NSA that mixes spheres, boxes and ellipsoids.
 *
 * Spheres fit poorly into corners and along flat or elongated boundaries.
 * For each candidate position this detector builds one shape of every kind
 * as large as self allows, then greedily keeps the shapes that cover the
 * most uncovered non-self space.
 *
 * Reference: S. Balachandran, D. Dasgupta, F. Nino and D. Garrett, "A
 * framework for evolving multi-shaped detectors in negative selection,"
 * IEEE FOCI, 2007.
 */
export class MultiShapeNSA extends BaseNSA {
  declare readonly params: Required<MultiShapeNSAParams>;

  /** Number of detectors kept per shape. Set by `fit`. */
  declare shapeCounts: Record<DetectorShape, number>;
  /** Kept spheres, or `null` when the shape is not used. Set by `fit`. */
  declare spheres: SphereDetectors | null;
  /** Kept boxes, or `null` when the shape is not used. Set by `fit`. */
  declare boxes: BoxDetectors | null;
  /** Kept ellipsoids, or `null` when the shape is not used. Set by `fit`. */
  declare ellipsoids: EllipsoidDetectors | null;
  /** Number of detectors kept over all shapes. Set by `fit`. */
  declare detectorCount: number;

  constructor(params: MultiShapeNSAParams = {}) {
    super(
      withDefaults(
        {
          nDetectors: 128,
          shapes: ["sphere", "box", "ellipsoid"] as readonly DetectorShape[],
          stretch: 3.0,
          maxCandidates: null,
        },
        params,
      ),
    );
  }

  protected fitDetectors(space: SelfSpace, rng: RandomState): void {
    const { shapes, stretch, nDetectors } = this.params;
    const valid =
      Array.isArray(shapes) &&
      shapes.length > 0 &&
      shapes.every((shape) => KNOWN_SHAPES.includes(shape as DetectorShape));
    if (!valid) {
      throw new ValueError(
        `shapes must be a non-empty subset of ${JSON.stringify(KNOWN_SHAPES)}, ` +
          `got: ${JSON.stringify(shapes)}`,
      );
    }
    if (stretch < 1) throw new ValueError("stretch must be at least 1");
    const budget = this.params.maxCandidates || Math.max(500, 4 * nDetectors);
    let points = space.sample(rng, budget);
    points = points.filterRows(Array.from(space.clearance(points), (value) => value > 0));
    if (points.rows === 0) {
      throw new ValueError(
        "No detector survived negative selection. Reduce selfRadius or increase maxCandidates.",
      );
    }
    const spheres = shapes.includes("sphere") ? this.buildSphere(space, points) : null;
    const boxes = shapes.includes("box") ? this.buildBox(space, rng, points) : null;
    const ellipsoids = shapes.includes("ellipsoid") ? this.buildEllipsoid(space, points) : null;

    const probes = space.nonselfProbes(rng, 2048);
    const built: [DetectorShape, (point: Float64Array, index: number) => number][] = [];
    if (spheres !== null) {
      built.push(["sphere", (point, j) => this.marginSphere(point, spheres, j)]);
    }
    if (boxes !== null) built.push(["box", (point, j) => this.marginBox(point, boxes, j)]);
    if (ellipsoids !== null) {
      built.push(["ellipsoid", (point, j) => this.marginEllipsoid(point, ellipsoids, j)]);
    }
    // Candidate `c` is shape `c / points.rows` at point `c % points.rows`.
    const total = built.length * points.rows;
    const hits = new Uint8Array(probes.rows * total);
    // Number of open probes inside each candidate.
    const gains = new Float64Array(total);
    const tie = new Float64Array(total);
    built.forEach(([, margin], shape) => {
      for (let j = 0; j < points.rows; j++) {
        const candidate = shape * points.rows + j;
        let largest = -Infinity;
        for (let p = 0; p < probes.rows; p++) {
          const value = margin(probes.row(p), j);
          if (value > largest) largest = value;
          if (value >= 0) {
            hits[p * total + candidate] = 1;
            gains[candidate]! += 1;
          }
        }
        if (probes.rows > 0) tie[candidate] = 1e-6 * Math.tanh(largest);
      }
    });
    const chosen: number[] = [];
    const open = new Uint8Array(probes.rows).fill(1);
    let nOpen = probes.rows;
    const available = new Uint8Array(total).fill(1);
    for (let round = 0; round < Math.min(nDetectors, total); round++) {
      let best = -1;
      let bestGain = -Infinity;
      for (let c = 0; c < total; c++) {
        const gain = available[c] ? gains[c]! + tie[c]! : -Infinity;
        if (best < 0 || gain > bestGain) {
          best = c;
          bestGain = gain;
        }
      }
      chosen.push(best);
      available[best] = 0;
      for (let p = 0; p < probes.rows; p++) {
        if (!open[p] || !hits[p * total + best]) continue;
        open[p] = 0;
        nOpen -= 1;
        for (let c = 0; c < total; c++) if (hits[p * total + c]) gains[c]! -= 1;
      }
      if (nOpen === 0) break;
    }
    const kept = (shape: DetectorShape): number[] => {
      const position = built.findIndex(([name]) => name === shape);
      return chosen
        .filter((candidate) => Math.floor(candidate / points.rows) === position)
        .map((candidate) => candidate % points.rows);
    };
    const index = { sphere: kept("sphere"), box: kept("box"), ellipsoid: kept("ellipsoid") };
    this.shapeCounts = {
      sphere: index.sphere.length,
      box: index.box.length,
      ellipsoid: index.ellipsoid.length,
    };
    this.spheres =
      spheres === null
        ? null
        : {
            centers: spheres.centers.selectRows(index.sphere),
            radii: Float64Array.from(index.sphere, (j) => spheres.radii[j]!),
          };
    this.boxes =
      boxes === null
        ? null
        : { lower: boxes.lower.selectRows(index.box), upper: boxes.upper.selectRows(index.box) };
    this.ellipsoids =
      ellipsoids === null
        ? null
        : {
            centers: ellipsoids.centers.selectRows(index.ellipsoid),
            normals: ellipsoids.normals.selectRows(index.ellipsoid),
            radii: Float64Array.from(index.ellipsoid, (j) => ellipsoids.radii[j]!),
          };
    this.detectorCount = chosen.length;
  }

  // -- construction: the largest tolerant shape at each point -------------

  protected buildSphere(space: SelfSpace, points: Matrix): SphereDetectors {
    return { centers: points, radii: space.clearance(points) };
  }

  protected buildBox(space: SelfSpace, rng: RandomState, points: Matrix): BoxDetectors {
    const lower = points.copy();
    const upper = points.copy();
    const samples = space.samples;
    const pad = space.selfRadius;
    const d = space.nFeatures;
    const low = new Float64Array(d);
    const high = new Float64Array(d);
    for (let i = 0; i < points.rows; i++) {
      const point = points.row(i);
      // Start from the largest cube, then push each face outwards.
      let nearest = Infinity;
      for (let s = 0; s < samples.rows; s++) {
        let gap = 0;
        for (let k = 0; k < d && gap < nearest; k++) {
          const side = Math.abs(samples.data[s * d + k]! - point[k]!);
          if (side > gap) gap = side;
        }
        if (gap < nearest) nearest = gap;
      }
      const half = Math.max(nearest - pad, 0);
      for (let k = 0; k < d; k++) {
        low[k] = Math.max(point[k]! - half, space.low[k]!);
        high[k] = Math.min(point[k]! + half, space.high[k]!);
      }
      for (const axis of rng.permutation(d)) {
        let left = -Infinity;
        let right = Infinity;
        for (let s = 0; s < samples.rows; s++) {
          let facing = true;
          for (let k = 0; k < d && facing; k++) {
            if (k === axis) continue;
            const value = samples.data[s * d + k]!;
            facing = value > low[k]! - pad && value < high[k]! + pad;
          }
          if (!facing) continue;
          const value = samples.data[s * d + axis]!;
          if (value <= point[axis]! && value > left) left = value;
          if (value >= point[axis]! && value < right) right = value;
        }
        low[axis] = Math.max(left + pad, space.low[axis]!);
        high[axis] = Math.min(right - pad, space.high[axis]!);
      }
      for (let k = 0; k < d; k++) {
        lower.data[i * d + k] = Math.min(low[k]!, point[k]!);
        upper.data[i * d + k] = Math.max(high[k]!, point[k]!);
      }
    }
    return { lower, upper };
  }

  protected buildEllipsoid(space: SelfSpace, points: Matrix): EllipsoidDetectors {
    const normals = space.awayFromSelf(points, 5);
    const radii = new Float64Array(points.rows);
    const samples = space.samples;
    for (let i = 0; i < points.rows; i++) {
      let gap = Infinity;
      for (let s = 0; s < samples.rows; s++) {
        const value = this.stretched(samples.row(s), points.row(i), normals.row(i));
        if (value < gap) gap = value;
      }
      // Padding by the self radius is safe: stretching only shrinks
      // distances.
      radii[i] = gap - space.selfRadius;
    }
    return { centers: points, normals, radii };
  }

  /**
   * Length of the offset from `center` to `point` after shrinking the
   * directions off `axis`.
   */
  protected stretched(
    point: ArrayLike<number>,
    center: ArrayLike<number>,
    axis: ArrayLike<number>,
  ): number {
    const { stretch } = this.params;
    let along = 0;
    let squared = 0;
    for (let k = 0; k < axis.length; k++) {
      const offset = point[k]! - center[k]!;
      along += offset * axis[k]!;
      squared += offset * offset;
    }
    const across = Math.max(squared - along * along, 0);
    return Math.sqrt(along * along + across / (stretch * stretch));
  }

  // -- signed margins: positive inside ------------------------------------

  /** Margin of `point` in sphere `j`. */
  protected marginSphere(point: ArrayLike<number>, spheres: SphereDetectors, j: number): number {
    const radius = spheres.radii[j]!;
    if (!(radius > 0)) return -Infinity;
    const center = spheres.centers.row(j);
    let total = 0;
    for (let k = 0; k < center.length; k++) total += (point[k]! - center[k]!) ** 2;
    return radius - Math.sqrt(total);
  }

  /** Margin of `point` in box `j`. */
  protected marginBox(point: ArrayLike<number>, boxes: BoxDetectors, j: number): number {
    const lower = boxes.lower.row(j);
    const upper = boxes.upper.row(j);
    let margin = Infinity;
    for (let k = 0; k < lower.length; k++) {
      margin = Math.min(margin, point[k]! - lower[k]!, upper[k]! - point[k]!);
    }
    return margin;
  }

  /** Margin of `point` in ellipsoid `j`. */
  protected marginEllipsoid(
    point: ArrayLike<number>,
    ellipsoids: EllipsoidDetectors,
    j: number,
  ): number {
    const radius = ellipsoids.radii[j]!;
    if (!(radius > 0)) return -Infinity;
    return radius - this.stretched(point, ellipsoids.centers.row(j), ellipsoids.normals.row(j));
  }

  protected score(Z: Matrix): Float64Array {
    let best: Float64Array = new Float64Array(Z.rows).fill(-Infinity);
    if (this.spheres !== null) {
      best = sphereMargin(Z, this.spheres.centers, this.spheres.radii);
    }
    const { boxes, ellipsoids } = this;
    for (let i = 0; i < Z.rows; i++) {
      const point = Z.row(i);
      let margin = best[i]!;
      if (boxes !== null) {
        for (let j = 0; j < boxes.lower.rows; j++) {
          margin = Math.max(margin, this.marginBox(point, boxes, j));
        }
      }
      if (ellipsoids !== null) {
        for (let j = 0; j < ellipsoids.centers.rows; j++) {
          margin = Math.max(margin, this.marginEllipsoid(point, ellipsoids, j));
        }
      }
      best[i] = margin;
    }
    return best;
  }
}
