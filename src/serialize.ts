/** Saving fitted detectors as plain data, and loading them again. */

import { ValueError } from "./core/errors.js";
import { Matrix } from "./core/matrix.js";
import { RandomState } from "./core/random.js";
import { registeredClass, registeredName } from "./core/registry.js";
import { SelfSpace } from "./space.js";

/** A detector as plain data. Produced by `detector.toJSON()`. */
export interface SavedModel {
  format: "nsa-od";
  /** Version of the layout of this object. */
  formatVersion: 1;
  /** Class name of the detector. */
  model: string;
  params: unknown;
  /** Fitted state. Empty when the detector was not fitted. */
  state: unknown;
}

const TYPED_ARRAYS = {
  f64: Float64Array,
  f32: Float32Array,
  i32: Int32Array,
  u32: Uint32Array,
  i16: Int16Array,
  u16: Uint16Array,
  i8: Int8Array,
  u8: Uint8Array,
} as const;

type Tagged = { $: string; [key: string]: unknown };

function encodeNumber(value: number): unknown {
  return Number.isFinite(value) ? value : { $: "num", v: String(value) };
}

function encodeNumbers(values: ArrayLike<number>): unknown[] {
  return Array.from(values, encodeNumber);
}

function decodeNumbers(values: unknown[]): number[] {
  return values.map((value) =>
    typeof value === "number" ? value : Number((value as { v: string }).v),
  );
}

function encode(value: unknown, path: string): unknown {
  if (value === null || value === undefined) return null;
  if (typeof value === "number") return encodeNumber(value);
  if (typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "function") {
    throw new ValueError(`Cannot save ${path}: functions cannot be saved`);
  }
  if (Array.isArray(value)) return value.map((item, i) => encode(item, `${path}[${i}]`));
  for (const [tag, type] of Object.entries(TYPED_ARRAYS)) {
    if (value instanceof type) return { $: tag, v: encodeNumbers(value) };
  }
  if (value instanceof Matrix) {
    return { $: "matrix", rows: value.rows, cols: value.cols, v: encodeNumbers(value.data) };
  }
  if (value instanceof SelfSpace) {
    return {
      $: "space",
      samples: encode(value.samples, path),
      low: encodeNumbers(value.low),
      high: encodeNumbers(value.high),
      selfRadius: value.selfRadius,
    };
  }
  if (value instanceof RandomState) {
    const state = value.getState();
    return {
      $: "rng",
      key: Array.from(state.key),
      pos: state.pos,
      hasGauss: state.hasGauss,
      gauss: state.gauss,
    };
  }
  if (value instanceof Map) {
    return {
      $: "map",
      v: Array.from(value, ([key, item]) => [encode(key, path), encode(item, path)]),
    };
  }
  if (value instanceof Set) {
    return { $: "set", v: Array.from(value, (item) => encode(item, path)) };
  }
  if (typeof value === "object") {
    if (registeredName(value) !== undefined) {
      return { $: "model", v: encodeModel(value) };
    }
    const prototype = Object.getPrototypeOf(value) as object | null;
    if (prototype !== Object.prototype && prototype !== null) {
      throw new ValueError(
        `Cannot save ${path}: objects of class ${value.constructor.name} cannot be saved`,
      );
    }
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value)) {
      if (key === "$") throw new ValueError(`Cannot save ${path}: the key "$" is reserved`);
      out[key] = encode(item, `${path}.${key}`);
    }
    return out;
  }
  throw new ValueError(`Cannot save ${path}: unsupported value of type ${typeof value}`);
}

function decode(value: unknown): unknown {
  if (value === null || typeof value !== "object") return value;
  if (Array.isArray(value)) return value.map(decode);
  const tagged = value as Tagged;
  const tag = tagged.$;
  if (tag === undefined) {
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value)) out[key] = decode(item);
    return out;
  }
  if (tag === "num") return Number(tagged.v);
  if (tag in TYPED_ARRAYS) {
    return TYPED_ARRAYS[tag as keyof typeof TYPED_ARRAYS].from(
      decodeNumbers(tagged.v as unknown[]),
    );
  }
  if (tag === "matrix") {
    return new Matrix(
      tagged.rows as number,
      tagged.cols as number,
      Float64Array.from(decodeNumbers(tagged.v as unknown[])),
    );
  }
  if (tag === "space") {
    const space = new SelfSpace(decode(tagged.samples) as Matrix, tagged.selfRadius as number);
    space.low = Float64Array.from(decodeNumbers(tagged.low as unknown[]));
    space.high = Float64Array.from(decodeNumbers(tagged.high as unknown[]));
    return space;
  }
  if (tag === "rng") {
    return new RandomState(0).setState({
      key: Uint32Array.from(tagged.key as number[]),
      pos: tagged.pos as number,
      hasGauss: tagged.hasGauss as boolean,
      gauss: tagged.gauss as number,
    });
  }
  if (tag === "map") {
    return new Map((tagged.v as [unknown, unknown][]).map(([k, v]) => [decode(k), decode(v)]));
  }
  if (tag === "set") return new Set((tagged.v as unknown[]).map(decode));
  if (tag === "model") return loadModel(tagged.v as SavedModel);
  throw new ValueError(`Cannot load a value tagged ${JSON.stringify(tag)}`);
}

/** Turn a detector into plain data. Use `detector.toJSON()` instead. */
export function encodeModel(detector: object): SavedModel {
  const name = registeredName(detector);
  if (name === undefined) {
    throw new ValueError(
      `Cannot save a ${detector.constructor.name}: its class is not registered. ` +
        "Call registerModel(name, Class) first.",
    );
  }
  const { params, ...state } = detector as { params: unknown };
  return {
    format: "nsa-od",
    formatVersion: 1,
    model: name,
    params: encode(params, `${name}.params`),
    state: encode(state, name),
  };
}

/**
 * Restore a detector saved with `detector.toJSON()` or
 * `JSON.stringify(detector)`.
 *
 * @param saved The saved object, or its JSON text.
 */
export function loadModel<T extends object = object>(saved: SavedModel | string): T {
  const data = (typeof saved === "string" ? JSON.parse(saved) : saved) as SavedModel;
  if (data === null || typeof data !== "object" || data.format !== "nsa-od") {
    throw new ValueError("Not a detector saved by nsa-od");
  }
  if (data.formatVersion !== 1) {
    throw new ValueError(
      `This detector was saved in format ${String(data.formatVersion)}, which this ` +
        "version of nsa-od cannot read",
    );
  }
  const Class = registeredClass(data.model);
  if (Class === undefined) throw new ValueError(`Unknown detector class: ${data.model}`);
  const model = new Class(decode(data.params));
  Object.assign(model, decode(data.state));
  return model as T;
}
