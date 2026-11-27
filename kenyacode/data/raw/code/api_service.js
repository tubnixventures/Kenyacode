export async function fetchPaginatedItems(baseUrl, page = 1, limit = 20) {
  const url = new URL(baseUrl);
  url.searchParams.set('page', String(page));
  url.searchParams.set('limit', String(limit));

  const response = await fetch(url.toString(), {
    headers: { Accept: 'application/json' },
  });

  if (!response.ok) {
    throw new Error(`Request failed with status ${response.status}`);
  }
  return response.json();
}

export function groupByCategory(records) {
  const grouped = new Map();
  for (const item of records) {
    const key = item.category || 'uncategorized';
    if (!grouped.has(key)) {
      grouped.set(key, []);
    }
    grouped.get(key).push(item);
  }
  return grouped;
}
