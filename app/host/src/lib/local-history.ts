/**
 * Keep the beginning of a local chat prompt stable for several turns instead
 * of shifting it by two messages on every send after message 40. Keep at least
 * the previous 40 entries, with up to eight extra entries between rollovers.
 * Do not expand large histories or resurrect older pictures outside the budget.
 */
export function localHistoryWindow<T extends { role: string; content: string; reasoning?: string; photos?: unknown[] }>(rows: T[]): T[] {
  if (rows.length <= 40) return rows;
  const limit = rows.length - 40;
  let start = Math.floor((limit - 1) / 8) * 8;
  while (start < limit && rows[start].role !== 'user') start++;
  let chars = 0;
  for (let i = start; i < rows.length; i++) {
    chars += rows[i].content.length + (rows[i].reasoning?.length ?? 0);
    if (chars > 128_000 || (i < limit && rows[i].photos?.length)) return rows.slice(-40);
  }
  return rows.slice(start);
}
