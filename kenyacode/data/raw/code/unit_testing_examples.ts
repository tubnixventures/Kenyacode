import assert from 'node:assert/strict';

export function clamp(value: number, min: number, max: number): number {
  if (min > max) {
    throw new RangeError('min must not exceed max');
  }
  return Math.min(max, Math.max(min, value));
}

export function chunkArray<T>(items: readonly T[], size: number): T[][] {
  if (!Number.isInteger(size) || size <= 0) {
    throw new RangeError('chunk size must be a positive integer');
  }
  const result: T[][] = [];
  for (let i = 0; i < items.length; i += size) {
    result.push(items.slice(i, i + size));
  }
  return result;
}

export function retryAsync<T>(
  task: () => Promise<T>,
  attempts: number
): Promise<T> {
  if (attempts < 1) {
    return Promise.reject(new RangeError('attempts must be at least 1'));
  }
  let remaining = attempts;
  const run = (): Promise<T> =>
    task().catch((err) => {
      remaining -= 1;
      if (remaining <= 0) {
        throw err;
      }
      return run();
    });
  return run();
}

export function runUnitTests(): void {
  assert.equal(clamp(5, 0, 10), 5);
  assert.equal(clamp(-3, 0, 10), 0);
  assert.equal(clamp(25, 0, 10), 10);
  assert.throws(() => clamp(1, 5, 2), RangeError);

  assert.deepEqual(chunkArray([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);
  assert.deepEqual(chunkArray([], 3), []);
  assert.throws(() => chunkArray([1, 2], 0), RangeError);
}
