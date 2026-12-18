/**
 * Delaunay triangulation of points in the plane or in space, and the
 * vertices of their Voronoi diagram.
 *
 * Points are inserted one at a time (Bowyer-Watson): the simplices whose
 * circumsphere contains the new point are removed, and the hole is filled
 * with simplices that join the point to the boundary of the hole. A vertex
 * "at infinity" closes the triangulation, so that points outside the
 * convex hull need no special case.
 *
 * The geometric tests use floating-point arithmetic with an error bound. A
 * test whose sign is not certain counts as "on the boundary", and a point
 * that cannot be inserted consistently is left out. Degenerate input
 * (collinear, coplanar, cocircular or duplicate points) therefore never
 * fails, but may give fewer simplices than exact arithmetic would.
 */

import { uniqueRows } from "../core/array.js";
import { ValueError } from "../core/errors.js";
import { Matrix } from "../core/matrix.js";
import { RandomState } from "../core/random.js";

/** Result of {@link delaunay}. */
export interface Delaunay {
  /**
   * Rows of the input that form each simplex: 3 per triangle in the plane,
   * 4 per tetrahedron in space.
   */
  simplices: Int32Array;
  /**
   * Center of the circumsphere of each simplex, one per row. These are the
   * finite vertices of the Voronoi diagram of the points.
   */
  circumcenters: Matrix;
}

// Error bounds of J. R. Shewchuk's predicates, as multiples of the sum of
// the absolute values of the terms of each determinant.
const EPSILON = 2 ** -53;
const ORIENT2_BOUND = (3 + 16 * EPSILON) * EPSILON;
const ORIENT3_BOUND = (7 + 56 * EPSILON) * EPSILON;
const CIRCLE_BOUND = (10 + 96 * EPSILON) * EPSILON;
const SPHERE_BOUND = (16 + 224 * EPSILON) * EPSILON;

/** 1 or -1 when the sign of `value` is certain given `bound`, else 0. */
function certain(value: number, bound: number): number {
  return value > bound ? 1 : value < -bound ? -1 : 0;
}

/** Incremental triangulation of `n` distinct points in `d` dimensions. */
class Triangulation {
  /** Vertices of each simplex, `d + 1` per simplex; `n` is the vertex at infinity. */
  vertices: Int32Array;
  /** Simplex across the facet opposite each vertex. */
  neighbors: Int32Array;
  /** 1 for simplices that were removed. */
  removed: Uint8Array;
  /** Number of simplex slots in use, removed ones included. */
  count = 0;
  private readonly width: number;
  private free: number[] = [];
  /** Insertion that last tested each simplex, and the outcome of the test. */
  private seen: Int32Array;
  private hit: Uint8Array;
  private stamp = 0;
  private last = 0;
  private readonly ids = new Int32Array(4);
  private readonly ridges = new Map<number, number>();

  constructor(
    private readonly xs: Float64Array,
    private readonly n: number,
    private readonly d: number,
  ) {
    this.width = d + 1;
    const capacity = 64;
    this.vertices = new Int32Array(capacity * this.width);
    this.neighbors = new Int32Array(capacity * this.width);
    this.removed = new Uint8Array(capacity);
    this.seen = new Int32Array(capacity).fill(-1);
    this.hit = new Uint8Array(capacity);
  }

  // -- predicates ---------------------------------------------------------

  /** Positive when `a`, `b`, `c` turn counterclockwise. */
  private orient2(a: number, b: number, c: number): number {
    const xs = this.xs;
    const left = (xs[2 * a]! - xs[2 * c]!) * (xs[2 * b + 1]! - xs[2 * c + 1]!);
    const right = (xs[2 * a + 1]! - xs[2 * c + 1]!) * (xs[2 * b]! - xs[2 * c]!);
    return certain(left - right, ORIENT2_BOUND * (Math.abs(left) + Math.abs(right)));
  }

  /** Positive when `p` is inside the circle through counterclockwise `a`, `b`, `c`. */
  private inCircle(a: number, b: number, c: number, p: number): number {
    const xs = this.xs;
    const px = xs[2 * p]!;
    const py = xs[2 * p + 1]!;
    const ax = xs[2 * a]! - px;
    const ay = xs[2 * a + 1]! - py;
    const bx = xs[2 * b]! - px;
    const by = xs[2 * b + 1]! - py;
    const cx = xs[2 * c]! - px;
    const cy = xs[2 * c + 1]! - py;
    const bxcy = bx * cy;
    const cxby = cx * by;
    const cxay = cx * ay;
    const axcy = ax * cy;
    const axby = ax * by;
    const bxay = bx * ay;
    const aLift = ax * ax + ay * ay;
    const bLift = bx * bx + by * by;
    const cLift = cx * cx + cy * cy;
    const det = aLift * (bxcy - cxby) + bLift * (cxay - axcy) + cLift * (axby - bxay);
    const size =
      (Math.abs(bxcy) + Math.abs(cxby)) * aLift +
      (Math.abs(cxay) + Math.abs(axcy)) * bLift +
      (Math.abs(axby) + Math.abs(bxay)) * cLift;
    return certain(det, CIRCLE_BOUND * size);
  }

  /** Sign of the volume of the tetrahedron `a`, `b`, `c`, `p`. */
  private orient3(a: number, b: number, c: number, p: number): number {
    const xs = this.xs;
    const px = xs[3 * p]!;
    const py = xs[3 * p + 1]!;
    const pz = xs[3 * p + 2]!;
    const ax = xs[3 * a]! - px;
    const ay = xs[3 * a + 1]! - py;
    const az = xs[3 * a + 2]! - pz;
    const bx = xs[3 * b]! - px;
    const by = xs[3 * b + 1]! - py;
    const bz = xs[3 * b + 2]! - pz;
    const cx = xs[3 * c]! - px;
    const cy = xs[3 * c + 1]! - py;
    const cz = xs[3 * c + 2]! - pz;
    const bxcy = bx * cy;
    const cxby = cx * by;
    const cxay = cx * ay;
    const axcy = ax * cy;
    const axby = ax * by;
    const bxay = bx * ay;
    const det = az * (bxcy - cxby) + bz * (cxay - axcy) + cz * (axby - bxay);
    const size =
      (Math.abs(bxcy) + Math.abs(cxby)) * Math.abs(az) +
      (Math.abs(cxay) + Math.abs(axcy)) * Math.abs(bz) +
      (Math.abs(axby) + Math.abs(bxay)) * Math.abs(cz);
    return certain(det, ORIENT3_BOUND * size);
  }

  /**
   * Positive when `p` is inside the sphere through `a`, `b`, `c`, `e`,
   * given that `orient3(a, b, c, e)` is positive.
   */
  private inSphere(a: number, b: number, c: number, e: number, p: number): number {
    const xs = this.xs;
    const px = xs[3 * p]!;
    const py = xs[3 * p + 1]!;
    const pz = xs[3 * p + 2]!;
    const ax = xs[3 * a]! - px;
    const ay = xs[3 * a + 1]! - py;
    const az = xs[3 * a + 2]! - pz;
    const bx = xs[3 * b]! - px;
    const by = xs[3 * b + 1]! - py;
    const bz = xs[3 * b + 2]! - pz;
    const cx = xs[3 * c]! - px;
    const cy = xs[3 * c + 1]! - py;
    const cz = xs[3 * c + 2]! - pz;
    const ex = xs[3 * e]! - px;
    const ey = xs[3 * e + 1]! - py;
    const ez = xs[3 * e + 2]! - pz;
    const axby = ax * by;
    const bxay = bx * ay;
    const bxcy = bx * cy;
    const cxby = cx * by;
    const cxey = cx * ey;
    const excy = ex * cy;
    const exay = ex * ay;
    const axey = ax * ey;
    const axcy = ax * cy;
    const cxay = cx * ay;
    const bxey = bx * ey;
    const exby = ex * by;
    const ab = axby - bxay;
    const bc = bxcy - cxby;
    const ce = cxey - excy;
    const ea = exay - axey;
    const ac = axcy - cxay;
    const be = bxey - exby;
    const abc = az * bc - bz * ac + cz * ab;
    const bce = bz * ce - cz * be + ez * bc;
    const cea = cz * ea + ez * ac + az * ce;
    const eab = ez * ab + az * be + bz * ea;
    const aLift = ax * ax + ay * ay + az * az;
    const bLift = bx * bx + by * by + bz * bz;
    const cLift = cx * cx + cy * cy + cz * cz;
    const eLift = ex * ex + ey * ey + ez * ez;
    const det = eLift * abc - cLift * eab + (bLift * cea - aLift * bce);
    const absAz = Math.abs(az);
    const absBz = Math.abs(bz);
    const absCz = Math.abs(cz);
    const absEz = Math.abs(ez);
    const size =
      ((Math.abs(cxey) + Math.abs(excy)) * absBz +
        (Math.abs(exby) + Math.abs(bxey)) * absCz +
        (Math.abs(bxcy) + Math.abs(cxby)) * absEz) *
        aLift +
      ((Math.abs(exay) + Math.abs(axey)) * absCz +
        (Math.abs(axcy) + Math.abs(cxay)) * absEz +
        (Math.abs(cxey) + Math.abs(excy)) * absAz) *
        bLift +
      ((Math.abs(axby) + Math.abs(bxay)) * absEz +
        (Math.abs(bxey) + Math.abs(exby)) * absAz +
        (Math.abs(exay) + Math.abs(axey)) * absBz) *
        cLift +
      ((Math.abs(bxcy) + Math.abs(cxby)) * absAz +
        (Math.abs(cxay) + Math.abs(axcy)) * absBz +
        (Math.abs(axby) + Math.abs(bxay)) * absCz) *
        eLift;
    return certain(det, SPHERE_BOUND * size);
  }

  /** Orientation of `d + 1` points: positive for the order simplices are kept in. */
  orient(ids: ArrayLike<number>): number {
    return this.d === 2
      ? this.orient2(ids[0]!, ids[1]!, ids[2]!)
      : this.orient3(ids[0]!, ids[1]!, ids[2]!, ids[3]!);
  }

  /**
   * Orientation of `simplex` with the vertex in `slot` replaced by `point`.
   *
   * For a finite simplex it is positive when `point` is on the same side of
   * the facet opposite `slot` as the simplex. For an infinite simplex,
   * `slot` must hold the vertex at infinity; the result is positive when
   * `point` is beyond its hull facet.
   */
  private side(simplex: number, slot: number, point: number): number {
    const base = simplex * this.width;
    for (let i = 0; i < this.width; i++) this.ids[i] = this.vertices[base + i]!;
    this.ids[slot] = point;
    return this.orient(this.ids);
  }

  /** Slot of the vertex at infinity in `simplex`, or -1 for a finite simplex. */
  infiniteSlot(simplex: number): number {
    const base = simplex * this.width;
    for (let i = 0; i < this.width; i++) if (this.vertices[base + i] === this.n) return i;
    return -1;
  }

  /**
   * Whether `point` lies strictly inside the smallest sphere through the
   * hull facet of an infinite simplex. Only used when `point` is on the
   * line or plane of that facet.
   */
  private inFacetSphere(simplex: number, slot: number, point: number): boolean {
    const { xs, d } = this;
    const base = simplex * this.width;
    const facet: number[] = [];
    for (let i = 0; i < this.width; i++) if (i !== slot) facet.push(this.vertices[base + i]!);
    if (d === 2) {
      const [a, b] = facet as [number, number];
      const px = xs[2 * point]!;
      const py = xs[2 * point + 1]!;
      return (
        (xs[2 * a]! - px) * (xs[2 * b]! - px) + (xs[2 * a + 1]! - py) * (xs[2 * b + 1]! - py) < 0
      );
    }
    const [a, b, c] = facet as [number, number, number];
    const ux = xs[3 * b]! - xs[3 * a]!;
    const uy = xs[3 * b + 1]! - xs[3 * a + 1]!;
    const uz = xs[3 * b + 2]! - xs[3 * a + 2]!;
    const vx = xs[3 * c]! - xs[3 * a]!;
    const vy = xs[3 * c + 1]! - xs[3 * a + 1]!;
    const vz = xs[3 * c + 2]! - xs[3 * a + 2]!;
    // Normal of the facet, and the center of its circumcircle relative to a.
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const area = nx * nx + ny * ny + nz * nz;
    if (!(area > 0)) return false;
    const uu = ux * ux + uy * uy + uz * uz;
    const vv = vx * vx + vy * vy + vz * vz;
    const cx = (vv * (ny * uz - nz * uy) + uu * (vy * nz - vz * ny)) / (2 * area);
    const cy = (vv * (nz * ux - nx * uz) + uu * (vz * nx - vx * nz)) / (2 * area);
    const cz = (vv * (nx * uy - ny * ux) + uu * (vx * ny - vy * nx)) / (2 * area);
    const gx = xs[3 * point]! - xs[3 * a]! - cx;
    const gy = xs[3 * point + 1]! - xs[3 * a + 1]! - cy;
    const gz = xs[3 * point + 2]! - xs[3 * a + 2]! - cz;
    return gx * gx + gy * gy + gz * gz < (cx * cx + cy * cy + cz * cz) * (1 - 1e-12);
  }

  /** Whether inserting `point` must remove `simplex`. */
  private conflicts(simplex: number, point: number): boolean {
    const slot = this.infiniteSlot(simplex);
    const v = this.vertices;
    const base = simplex * this.width;
    if (slot < 0) {
      return this.d === 2
        ? this.inCircle(v[base]!, v[base + 1]!, v[base + 2]!, point) > 0
        : this.inSphere(v[base]!, v[base + 1]!, v[base + 2]!, v[base + 3]!, point) > 0;
    }
    const side = this.side(simplex, slot, point);
    return side > 0 || (side === 0 && this.inFacetSphere(simplex, slot, point));
  }

  // -- storage ------------------------------------------------------------

  private allocate(): number {
    const reused = this.free.pop();
    if (reused !== undefined) {
      this.removed[reused] = 0;
      return reused;
    }
    if (this.count === this.removed.length) {
      const capacity = 2 * this.count;
      const grow = <T extends Int32Array | Uint8Array>(old: T, size: number, fill = 0): T => {
        const next = new (old.constructor as new (length: number) => T)(size);
        if (fill !== 0) next.fill(fill);
        next.set(old);
        return next;
      };
      this.vertices = grow(this.vertices, capacity * this.width);
      this.neighbors = grow(this.neighbors, capacity * this.width);
      this.removed = grow(this.removed, capacity);
      this.seen = grow(this.seen, capacity, -1);
      this.hit = grow(this.hit, capacity);
    }
    return this.count++;
  }

  /**
   * Start from one simplex, given as `d + 1` points in general position,
   * and the infinite simplices on its facets.
   */
  start(first: number[]): void {
    const { width, n } = this;
    const ids = first.slice();
    if (this.orient(ids) < 0) [ids[0], ids[1]] = [ids[1]!, ids[0]!];
    const simplices: number[][] = [ids];
    for (let slot = 0; slot < width; slot++) {
      // Swapping two other vertices makes "beyond the facet" the positive side.
      const outer = ids.slice();
      outer[slot] = n;
      const a = (slot + 1) % width;
      const b = (slot + 2) % width;
      [outer[a], outer[b]] = [outer[b]!, outer[a]!];
      simplices.push(outer);
    }
    for (const simplex of simplices) {
      const index = this.allocate();
      this.vertices.set(simplex, index * width);
    }
    // Each pair of these simplices shares the facet that lacks one vertex of each.
    for (let s = 0; s < simplices.length; s++) {
      for (let slot = 0; slot < width; slot++) {
        const missing = simplices[s]![slot]!;
        const other = simplices.findIndex((simplex) => !simplex.includes(missing));
        this.neighbors[s * width + slot] = other;
      }
    }
    this.last = 0;
  }

  // -- insertion ----------------------------------------------------------

  /** A simplex that contains `point`, or is likely to conflict with it. */
  private locate(point: number): number {
    const { width } = this;
    let simplex = this.last;
    let previous = -1;
    const limit = 4 * (this.count - this.free.length) + 16;
    for (let step = 0; step < limit; step++) {
      const base = simplex * width;
      const slot = this.infiniteSlot(simplex);
      if (slot >= 0) {
        if (this.side(simplex, slot, point) > 0) return simplex;
        const inner = this.neighbors[base + slot]!;
        // Coming from inside, the point is on the hull facet within rounding.
        if (inner === previous) return simplex;
        previous = simplex;
        simplex = inner;
        continue;
      }
      let next = -1;
      for (let i = 0; i < width && next < 0; i++) {
        const across = this.neighbors[base + i]!;
        if (across !== previous && this.side(simplex, i, point) < 0) next = across;
      }
      if (next < 0) return simplex;
      previous = simplex;
      simplex = next;
    }
    return -1;
  }

  /**
   * Insert `point`. Returns false, and changes nothing, when it cannot be
   * inserted consistently: a duplicate of a vertex within rounding, for
   * example.
   */
  insert(point: number): boolean {
    const { width, d, n } = this;
    const stamp = ++this.stamp;
    let seed = this.locate(point);
    if (seed < 0 || !this.conflicts(seed, point)) {
      seed = -1;
      for (let s = 0; s < this.count && seed < 0; s++) {
        if (!this.removed[s] && this.conflicts(s, point)) seed = s;
      }
      if (seed < 0) return false;
    }

    // The hole: connected simplices that conflict with the point.
    const hole = [seed];
    this.seen[seed] = stamp;
    this.hit[seed] = 1;
    const inHole = (simplex: number): boolean =>
      this.seen[simplex] === stamp && this.hit[simplex] === 1;
    let scanned = 0;
    for (;;) {
      for (; scanned < hole.length; scanned++) {
        const base = hole[scanned]! * width;
        for (let i = 0; i < width; i++) {
          const across = this.neighbors[base + i]!;
          if (this.seen[across] === stamp) continue;
          this.seen[across] = stamp;
          this.hit[across] = this.conflicts(across, point) ? 1 : 0;
          if (this.hit[across]) hole.push(across);
        }
      }
      // The point must see every finite facet of the boundary from inside.
      // Where rounding says otherwise, the simplex behind the facet joins
      // the hole, as it would in exact arithmetic.
      const size = hole.length;
      for (let index = 0; index < size; index++) {
        const simplex = hole[index]!;
        const slot = this.infiniteSlot(simplex);
        for (let i = 0; i < width; i++) {
          if (slot >= 0 && i !== slot) continue;
          const across = this.neighbors[simplex * width + i]!;
          if (inHole(across) || this.side(simplex, i, point) > 0) continue;
          this.hit[across] = 1;
          hole.push(across);
        }
      }
      if (hole.length === size) break;
    }

    // One new simplex per boundary facet: the old one with the vertex
    // opposite the facet replaced by the point.
    const origin: number[] = [];
    const facet: number[] = [];
    for (const simplex of hole) {
      for (let i = 0; i < width; i++) {
        if (!inHole(this.neighbors[simplex * width + i]!)) {
          origin.push(simplex);
          facet.push(i);
        }
      }
    }
    const created = origin.length;
    if (created === 0) return false;
    // New simplices are neighbours where they share a facet through the point.
    const links = new Int32Array(created * width).fill(-1);
    const ridges = this.ridges;
    ridges.clear();
    for (let s = 0; s < created; s++) {
      const base = origin[s]! * width;
      for (let j = 0; j < width; j++) {
        if (j === facet[s]) continue;
        let key: number;
        if (d === 2) {
          key = this.vertices[base + (3 - j - facet[s]!)]!;
        } else {
          let low = n + 1;
          let high = -1;
          for (let i = 0; i < width; i++) {
            if (i === j || i === facet[s]) continue;
            const vertex = this.vertices[base + i]!;
            if (vertex < low) low = vertex;
            if (vertex > high) high = vertex;
          }
          key = low * (n + 1) + high;
        }
        const mate = ridges.get(key);
        if (mate === undefined) {
          ridges.set(key, s * width + j);
        } else {
          ridges.delete(key);
          links[s * width + j] = mate;
          links[mate] = s * width + j;
        }
      }
    }
    if (ridges.size > 0) return false;

    const fresh = origin.map(() => this.allocate());
    for (let s = 0; s < created; s++) {
      const index = fresh[s]!;
      const old = origin[s]!;
      const slot = facet[s]!;
      for (let i = 0; i < width; i++)
        this.vertices[index * width + i] = this.vertices[old * width + i]!;
      this.vertices[index * width + slot] = point;
      for (let j = 0; j < width; j++) {
        if (j !== slot)
          this.neighbors[index * width + j] = fresh[Math.floor(links[s * width + j]! / width)]!;
      }
      const across = this.neighbors[old * width + slot]!;
      this.neighbors[index * width + slot] = across;
      for (let j = 0; j < width; j++) {
        if (this.neighbors[across * width + j] === old) this.neighbors[across * width + j] = index;
      }
      if (this.infiniteSlot(index) < 0 || s === 0) this.last = index;
    }
    for (const simplex of hole) {
      this.removed[simplex] = 1;
      this.free.push(simplex);
    }
    return true;
  }
}

/**
 * Order in which the points are inserted: random rounds of doubling size,
 * each sorted along a space-filling curve. Consecutive points are then
 * close to each other, and no input order is slow.
 */
function insertionOrder(xs: Float64Array, n: number, d: number): Int32Array {
  const bits = d === 2 ? 15 : 10;
  const low = new Float64Array(d).fill(Infinity);
  const high = new Float64Array(d).fill(-Infinity);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < d; k++) {
      low[k] = Math.min(low[k]!, xs[i * d + k]!);
      high[k] = Math.max(high[k]!, xs[i * d + k]!);
    }
  }
  const code = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let value = 0;
    for (let k = 0; k < d; k++) {
      const span = high[k]! - low[k]!;
      const cell = span > 0 ? Math.floor(((xs[i * d + k]! - low[k]!) / span) * (2 ** bits - 1)) : 0;
      for (let bit = 0; bit < bits; bit++) value |= ((cell >> bit) & 1) << (bit * d + k);
    }
    code[i] = value;
  }
  const order = new RandomState(0).permutation(n);
  const bounds = [n];
  while (bounds[bounds.length - 1]! > 64) bounds.push(bounds[bounds.length - 1]! >> 1);
  bounds.push(0);
  for (let round = bounds.length - 1; round > 0; round--) {
    order.subarray(bounds[round]!, bounds[round - 1]!).sort((a, b) => code[a]! - code[b]! || a - b);
  }
  return order;
}

/** Center of the sphere through the `d + 1` points `ids`, or null if they are degenerate. */
function circumcenter(xs: Float64Array, d: number, ids: ArrayLike<number>): number[] | null {
  const a = ids[0]! * d;
  if (d === 2) {
    const bx = xs[ids[1]! * 2]! - xs[a]!;
    const by = xs[ids[1]! * 2 + 1]! - xs[a + 1]!;
    const cx = xs[ids[2]! * 2]! - xs[a]!;
    const cy = xs[ids[2]! * 2 + 1]! - xs[a + 1]!;
    const scale = 2 * (bx * cy - by * cx);
    const bb = bx * bx + by * by;
    const cc = cx * cx + cy * cy;
    const center = [xs[a]! + (cy * bb - by * cc) / scale, xs[a + 1]! + (bx * cc - cx * bb) / scale];
    return center.every(Number.isFinite) ? center : null;
  }
  const bx = xs[ids[1]! * 3]! - xs[a]!;
  const by = xs[ids[1]! * 3 + 1]! - xs[a + 1]!;
  const bz = xs[ids[1]! * 3 + 2]! - xs[a + 2]!;
  const cx = xs[ids[2]! * 3]! - xs[a]!;
  const cy = xs[ids[2]! * 3 + 1]! - xs[a + 1]!;
  const cz = xs[ids[2]! * 3 + 2]! - xs[a + 2]!;
  const ex = xs[ids[3]! * 3]! - xs[a]!;
  const ey = xs[ids[3]! * 3 + 1]! - xs[a + 1]!;
  const ez = xs[ids[3]! * 3 + 2]! - xs[a + 2]!;
  const bb = bx * bx + by * by + bz * bz;
  const cc = cx * cx + cy * cy + cz * cz;
  const ee = ex * ex + ey * ey + ez * ez;
  // Cross products c x e, e x b and b x c.
  const cex = cy * ez - cz * ey;
  const cey = cz * ex - cx * ez;
  const cez = cx * ey - cy * ex;
  const ebx = ey * bz - ez * by;
  const eby = ez * bx - ex * bz;
  const ebz = ex * by - ey * bx;
  const bcx = by * cz - bz * cy;
  const bcy = bz * cx - bx * cz;
  const bcz = bx * cy - by * cx;
  const scale = 2 * (bx * cex + by * cey + bz * cez);
  const center = [
    xs[a]! + (bb * cex + cc * ebx + ee * bcx) / scale,
    xs[a + 1]! + (bb * cey + cc * eby + ee * bcy) / scale,
    xs[a + 2]! + (bb * cez + cc * ebz + ee * bcz) / scale,
  ];
  return center.every(Number.isFinite) ? center : null;
}

/**
 * Delaunay triangulation of points in two or three dimensions.
 *
 * Duplicate rows count once. When all points lie on one line (or, in three
 * dimensions, in one plane) there is no triangulation and the result is
 * empty. Points that are cocircular (cospherical) have several Delaunay
 * triangulations; one of them is returned, so some circumcenters repeat.
 *
 * @param points One point per row, with 2 or 3 columns.
 */
export function delaunay(points: Matrix): Delaunay {
  const d = points.cols;
  if (d !== 2 && d !== 3) {
    throw new ValueError(`delaunay needs points with 2 or 3 columns, got: ${d}`);
  }
  const width = d + 1;
  const empty: Delaunay = { simplices: new Int32Array(0), circumcenters: Matrix.empty(d) };
  const { rows: sites, inverse } = uniqueRows(points);
  const n = sites.rows;
  if (n < width) return empty;
  // Row of the input that stands for each distinct point.
  const source = new Int32Array(n).fill(-1);
  for (let i = 0; i < points.rows; i++) if (source[inverse[i]!]! < 0) source[inverse[i]!] = i;

  const xs = sites.data;
  const mesh = new Triangulation(xs, n, d);
  const order = insertionOrder(xs, n, d);
  // The first simplex: the first points, in insertion order, that span the space.
  const first = [order[0]!];
  const used = new Uint8Array(n);
  used[order[0]!] = 1;
  for (let i = 1; i < n && first.length < width; i++) {
    const candidate = order[i]!;
    if (first.length === 1) {
      // Distinct rows, so any second point will do.
    } else if (first.length === 2 && d === 3) {
      // A third point off the line through the first two.
      const [a, b] = first as [number, number];
      let offLine = false;
      for (let k = 0; k < 3 && !offLine; k++) {
        const u = (k + 1) % 3;
        const v = (k + 2) % 3;
        const left = (xs[3 * b + u]! - xs[3 * a + u]!) * (xs[3 * candidate + v]! - xs[3 * a + v]!);
        const right = (xs[3 * b + v]! - xs[3 * a + v]!) * (xs[3 * candidate + u]! - xs[3 * a + u]!);
        offLine = certain(left - right, ORIENT2_BOUND * (Math.abs(left) + Math.abs(right))) !== 0;
      }
      if (!offLine) continue;
    } else if (mesh.orient([...first, candidate]) === 0) {
      continue;
    }
    first.push(candidate);
    used[candidate] = 1;
  }
  if (first.length < width) return empty;
  mesh.start(first);
  for (const point of order) if (!used[point]) mesh.insert(point);

  const simplices: number[] = [];
  const centers: number[][] = [];
  for (let s = 0; s < mesh.count; s++) {
    if (mesh.removed[s] || mesh.infiniteSlot(s) >= 0) continue;
    const ids = mesh.vertices.subarray(s * width, (s + 1) * width);
    const center = circumcenter(xs, d, ids);
    if (center === null) continue;
    for (const id of ids) simplices.push(source[id]!);
    centers.push(center);
  }
  return { simplices: Int32Array.from(simplices), circumcenters: Matrix.from(centers, d) };
}

/**
 * Finite vertices of the Voronoi diagram of points in two or three
 * dimensions: the circumcenters of their Delaunay simplices.
 *
 * Cocircular (cospherical) points give the same vertex more than once, up
 * to rounding. Degenerate input gives no vertices; see {@link delaunay}.
 */
export function voronoiVertices(points: Matrix): Matrix {
  return delaunay(points).circumcenters;
}
