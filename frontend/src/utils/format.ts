/**
 * Safe numeric & date formatting helpers that never throw on null, undefined, or NaN.
 */

export function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

export function safeFixed(
  value: unknown,
  digits = 2,
  fallback = 'Not evaluated'
): string {
  if (!isFiniteNumber(value)) return fallback;
  return value.toFixed(digits);
}

export function safePercent(
  value: unknown,
  digits = 1,
  fallback = 'Not evaluated'
): string {
  if (!isFiniteNumber(value)) return fallback;
  return `${(value * 100).toFixed(digits)}%`;
}
