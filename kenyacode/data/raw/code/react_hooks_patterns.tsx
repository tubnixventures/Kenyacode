import { useEffect, useState } from 'react';

export function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value);

  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);

  return debounced;
}

export interface FilterBarProps {
  query: string;
  onQueryChange: (next: string) => void;
  onReset: () => void;
}

export function SearchFilterBar({ query, onQueryChange, onReset }: FilterBarProps) {
  return (
    <div className="flex items-center gap-3">
      <input
        type="search"
        value={query}
        onChange={(event) => onQueryChange(event.target.value)}
        placeholder="Filter items..."
        className="flex-1 px-3 py-2 text-sm border border-slate-300 rounded"
      />
      {query && (
        <button
          type="button"
          onClick={onReset}
          className="px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 rounded"
        >
          Clear
        </button>
      )}
    </div>
  );
}
