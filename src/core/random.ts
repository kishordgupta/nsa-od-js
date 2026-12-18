import { ValueError } from "./errors.js";
import { Matrix } from "./matrix.js";

const N = 624;
const M = 397;

/** Saved state of a {@link RandomState}. */
export interface RandomStateSnapshot {
  key: Uint32Array;
  pos: number;
  hasGauss: boolean;
  gauss: number;
}

/** Seed accepted by detectors: an integer, a generator to share, or nothing. */
export type RandomSeed = number | RandomState | null | undefined;

/**
 * Seeded pseudo-random number generator (Mersenne Twister, MT19937).
 *
 * It produces the same stream as NumPy's `numpy.random.RandomState` for the
 * same integer seed, and its methods draw values the same way. This keeps
 * the detectors comparable with the Python package `nsa-od`.
 */
export class RandomState {
  private key = new Uint32Array(N);
  private pos = N;
  private hasGauss = false;
  private gauss = 0;

  /**
   * @param seed Integer in [0, 2^32). `null` or `undefined` seeds from the
   * clock and `Math.random`, which is not reproducible.
   */
  constructor(seed?: number | null) {
    if (seed === undefined || seed === null) {
      seed = (Math.floor(Math.random() * 0x100000000) ^ Date.now()) >>> 0;
    }
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
      throw new ValueError(`Seed must be an integer between 0 and 2**32 - 1, got: ${seed}`);
    }
    let value = seed >>> 0;
    for (let i = 0; i < N; i++) {
      this.key[i] = value;
      value = (Math.imul(1812433253, value ^ (value >>> 30)) + i + 1) >>> 0;
    }
  }

  /** Copy of the internal state, to restore with {@link setState}. */
  getState(): RandomStateSnapshot {
    return { key: this.key.slice(), pos: this.pos, hasGauss: this.hasGauss, gauss: this.gauss };
  }

  setState(state: RandomStateSnapshot): this {
    this.key = Uint32Array.from(state.key);
    this.pos = state.pos;
    this.hasGauss = state.hasGauss;
    this.gauss = state.gauss;
    return this;
  }

  /** Independent generator that continues from the same state. */
  clone(): RandomState {
    return new RandomState(0).setState(this.getState());
  }

  private refill(): void {
    const key = this.key;
    let y: number;
    let i = 0;
    for (; i < N - M; i++) {
      y = (key[i]! & 0x80000000) | (key[i + 1]! & 0x7fffffff);
      key[i] = key[i + M]! ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    }
    for (; i < N - 1; i++) {
      y = (key[i]! & 0x80000000) | (key[i + 1]! & 0x7fffffff);
      key[i] = key[i + M - N]! ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    }
    y = (key[N - 1]! & 0x80000000) | (key[0]! & 0x7fffffff);
    key[N - 1] = key[M - 1]! ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    this.pos = 0;
  }

  /** Next 32-bit unsigned integer. */
  nextUint32(): number {
    if (this.pos >= N) this.refill();
    let y = this.key[this.pos++]!;
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  /** Uniform number in [0, 1) with 53 random bits. */
  random(): number {
    const a = this.nextUint32() >>> 5;
    const b = this.nextUint32() >>> 6;
    return (a * 67108864 + b) / 9007199254740992;
  }

  /** Uniform number in [low, high). */
  uniform(low = 0, high = 1): number {
    return low + (high - low) * this.random();
  }

  /** Normally distributed number. */
  normal(loc = 0, scale = 1): number {
    return loc + scale * this.standardNormal();
  }

  private standardNormal(): number {
    if (this.hasGauss) {
      const value = this.gauss;
      this.hasGauss = false;
      this.gauss = 0;
      return value;
    }
    let x1: number;
    let x2: number;
    let r2: number;
    do {
      x1 = 2 * this.random() - 1;
      x2 = 2 * this.random() - 1;
      r2 = x1 * x1 + x2 * x2;
    } while (r2 >= 1 || r2 === 0);
    const f = Math.sqrt((-2 * Math.log(r2)) / r2);
    this.gauss = f * x1;
    this.hasGauss = true;
    return f * x2;
  }

  /** Number from the standard Gumbel distribution. */
  gumbel(loc = 0, scale = 1): number {
    for (;;) {
      const u = 1 - this.random();
      if (u < 1) return loc - scale * Math.log(-Math.log(u));
    }
  }

  /** Integer in [0, max], both ends included. */
  private interval(max: number): number {
    if (max === 0) return 0;
    if (max > 0xffffffff) throw new ValueError("Range of random integers is too large");
    let mask = max;
    mask |= mask >>> 1;
    mask |= mask >>> 2;
    mask |= mask >>> 4;
    mask |= mask >>> 8;
    mask |= mask >>> 16;
    mask >>>= 0;
    let value: number;
    do {
      value = (this.nextUint32() & mask) >>> 0;
    } while (value > max);
    return value;
  }

  /**
   * Random integer. `randint(high)` draws from [0, high); `randint(low,
   * high)` draws from [low, high).
   */
  randint(low: number, high?: number): number {
    if (high === undefined) {
      high = low;
      low = 0;
    }
    if (!(high > low)) throw new ValueError(`randint needs low < high, got ${low}, ${high}`);
    return low + this.interval(high - low - 1);
  }

  /** `size` random integers in [low, high). */
  randintArray(size: number, low: number, high: number): Int32Array {
    const out = new Int32Array(size);
    for (let i = 0; i < size; i++) out[i] = this.randint(low, high);
    return out;
  }

  /** Shuffle an array in place. */
  shuffle<T extends { [index: number]: number; length: number }>(values: T): T {
    for (let i = values.length - 1; i > 0; i--) {
      const j = this.interval(i);
      const held = values[i]!;
      values[i] = values[j]!;
      values[j] = held;
    }
    return values;
  }

  /**
   * Random order. A number `n` gives a shuffled `0 .. n - 1`; an array gives
   * a shuffled copy of it.
   */
  permutation(source: number | ArrayLike<number>): Int32Array {
    let out: Int32Array;
    if (typeof source === "number") {
      out = new Int32Array(source);
      for (let i = 0; i < source; i++) out[i] = i;
    } else {
      out = Int32Array.from(source);
    }
    return this.shuffle(out);
  }

  /**
   * `size` indices drawn from `0 .. n - 1`.
   *
   * With `replace` false, no index repeats and `size` may not exceed `n`.
   * `p` gives the probability of each index and needs `replace` true.
   */
  choice(n: number, size: number, replace = true, p?: ArrayLike<number>): Int32Array {
    if (n < 1) throw new ValueError("choice needs at least one item");
    if (p !== undefined) {
      if (!replace) throw new ValueError("choice with p needs replace = true");
      const cdf = new Float64Array(n);
      let total = 0;
      for (let i = 0; i < n; i++) {
        total += p[i]!;
        cdf[i] = total;
      }
      const out = new Int32Array(size);
      for (let s = 0; s < size; s++) {
        const u = this.random() * total;
        let low = 0;
        let high = n;
        while (low < high) {
          const mid = (low + high) >>> 1;
          if (cdf[mid]! <= u) low = mid + 1;
          else high = mid;
        }
        out[s] = Math.min(low, n - 1);
      }
      return out;
    }
    if (replace) return this.randintArray(size, 0, n);
    if (size > n) throw new ValueError("Cannot take a larger sample than the population");
    return this.permutation(n).slice(0, size);
  }

  /** `size` uniform numbers in [low, high). */
  uniformArray(size: number, low = 0, high = 1): Float64Array {
    const out = new Float64Array(size);
    for (let i = 0; i < size; i++) out[i] = low + (high - low) * this.random();
    return out;
  }

  /** `size` normally distributed numbers. */
  normalArray(size: number, loc = 0, scale = 1): Float64Array {
    const out = new Float64Array(size);
    for (let i = 0; i < size; i++) out[i] = loc + scale * this.standardNormal();
    return out;
  }

  /**
   * Matrix of `rows` points drawn uniformly from a box: column `j` lies in
   * [low[j], high[j]). Values are drawn row by row.
   */
  uniformMatrix(rows: number, low: ArrayLike<number>, high: ArrayLike<number>): Matrix {
    const cols = low.length;
    const out = new Matrix(rows, cols);
    for (let i = 0; i < rows; i++) {
      const offset = i * cols;
      for (let j = 0; j < cols; j++) {
        out.data[offset + j] = low[j]! + (high[j]! - low[j]!) * this.random();
      }
    }
    return out;
  }

  /** Matrix of normally distributed numbers, drawn row by row. */
  normalMatrix(rows: number, cols: number, loc = 0, scale = 1): Matrix {
    return new Matrix(rows, cols, this.normalArray(rows * cols, loc, scale));
  }
}

/**
 * Turn a seed into a generator. A {@link RandomState} is returned as it is,
 * so that several detectors can share one stream.
 */
export function checkRandomState(seed: RandomSeed): RandomState {
  if (seed instanceof RandomState) return seed;
  if (seed === null || seed === undefined) return new RandomState();
  if (typeof seed === "number") return new RandomState(seed);
  throw new ValueError(`randomState must be an integer, a RandomState or null, got: ${seed}`);
}
