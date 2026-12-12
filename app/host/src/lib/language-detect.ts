import { LANGUAGES, type Language } from './i18n';

/**
 * The first start (nothing saved yet) opens in the language of the computer (#3723): the first of the browser's preferred languages that
 * PolyStrata has. Portuguese defaults to Brazil unless the region is Portugal. Null when no language matches.
 */
export function detectLanguage(tags: readonly string[] | null | undefined): Language | null {
  for (const raw of tags ?? []) {
    const [base, region] = String(raw).toLowerCase().split(/[-_.]/);
    if (base === 'pt' && region === 'pt') return 'pt-PT';
    const found = LANGUAGES.find(l => l.value === base);
    if (found) return found.value;
  }
  return null;
}
