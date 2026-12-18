/**
 * Thrown when a parameter or an input has an invalid value, or when no
 * detector can be generated from the data.
 */
export class ValueError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ValueError";
  }
}

/** Thrown when a method that needs a fitted detector is called before `fit`. */
export class NotFittedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NotFittedError";
  }
}
