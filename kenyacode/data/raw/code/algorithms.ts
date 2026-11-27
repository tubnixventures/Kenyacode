export interface SearchResult {
  found: boolean;
  index: number;
}

export function binarySearch(sortedValues: number[], target: number): SearchResult {
  let low = 0;
  let high = sortedValues.length - 1;

  while (low <= high) {
    const mid = low + Math.floor((high - low) / 2);
    const value = sortedValues[mid];
    if (value === target) {
      return { found: true, index: mid };
    }
    if (value < target) {
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  return { found: false, index: -1 };
}

export function mergeSortedArrays(left: number[], right: number[]): number[] {
  const merged: number[] = [];
  let i = 0;
  let j = 0;
  while (i < left.length && j < right.length) {
    if (left[i] <= right[j]) {
      merged.push(left[i++]);
    } else {
      merged.push(right[j++]);
    }
  }
  while (i < left.length) merged.push(left[i++]);
  while (j < right.length) merged.push(right[j++]);
  return merged;
}
