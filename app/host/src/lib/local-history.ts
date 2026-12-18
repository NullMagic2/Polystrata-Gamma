/**
 * Keep the text prefix stable across turns. Earlier pictures stay in the
 * transcript, but only the recent window is eligible for pixel retrieval.
 */
export function localHistoryWindow<T extends { role: string; content: string; photos?: unknown[] }>(rows: T[]): T[] {
  if (rows.length <= 40) return rows;
  return rows.map((row, i) => i < rows.length - 40 && row.photos?.length ? { ...row, photos: undefined } : row);
}
