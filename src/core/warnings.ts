/** Function that receives the warnings of the library. */
export type WarningHandler = (message: string) => void;

const defaultHandler: WarningHandler = (message) => {
  console.warn(`nsa-od: ${message}`);
};

let handler: WarningHandler = defaultHandler;

/**
 * Replace the function that receives warnings, such as the one raised when
 * the threshold falls back to the training scores. `null` restores the
 * default, which writes to `console.warn`.
 *
 * @returns The previous handler.
 */
export function setWarningHandler(next: WarningHandler | null): WarningHandler {
  const previous = handler;
  handler = next ?? defaultHandler;
  return previous;
}

/** Send a warning to the current handler. */
export function warn(message: string): void {
  handler(message);
}
