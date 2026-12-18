/**
 * Merge the options a caller passed into the defaults of a detector.
 * Options that are `undefined` keep their default.
 */
export function withDefaults<D extends object, P extends object>(defaults: D, params: P): D & P {
  const out = { ...defaults } as Record<string, unknown>;
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) out[key] = value;
  }
  return out as D & P;
}
