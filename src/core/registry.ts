/** Names of the detector classes, used to save and load fitted detectors. */

/** Constructor of a detector class that takes one options object. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type RegisteredClass = new (params?: any) => object;

const byName = new Map<string, RegisteredClass>();
const byClass = new Map<RegisteredClass, string>();

/** Make a detector class known under `name`, so that it can be saved and loaded. */
export function registerModel(name: string, modelClass: RegisteredClass): void {
  byName.set(name, modelClass);
  byClass.set(modelClass, name);
}

export function registeredClass(name: string): RegisteredClass | undefined {
  return byName.get(name);
}

export function registeredName(instance: object): string | undefined {
  return byClass.get(instance.constructor as RegisteredClass);
}
