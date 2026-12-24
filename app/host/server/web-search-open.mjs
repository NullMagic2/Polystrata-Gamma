/**
 * Robot-friendly, zero-CAPTCHA open JSON APIs (Wikipedia MediaWiki API + OpenLibrary Search API)
 * and the default smart built-in search wrapper.
 *
 * By default, PolyStrata follows the parent strategy first: polite paced DuckDuckGo -> Bing HTML
 * search with session caching and backoff (`createDuckDuckGoSearch`). When both DuckDuckGo and
 * Bing are rate-limited / CAPTCHA-challenged (or return zero results), this module automatically
 * falls back to official, bot-friendly open JSON APIs instead of failing or pushing the agent to
 * open Google/Bing search pages in a browser.
 */
import { createDuckDuckGoSearch, DDG_PROVIDER_ID, SearchUnavailable } from './web-search-ddg.mjs';

const OPEN_API_UA = 'PolyStrata/0.2 (+https://github.com/Niko1221/Strata)';
const OPEN_CACHE_MS = 30 * 60 * 1000;
const OPEN_CACHE_SIZE = 120;

const stripHtml = html => String(html ?? '')
  .replace(/<[^>]*>/g, '')
  .replace(/&quot;/g, '"')
  .replace(/&#39;|&apos;/g, "'")
  .replace(/&amp;/g, '&')
  .replace(/&lt;/g, '<')
  .replace(/&gt;/g, '>')
  .replace(/\s+/g, ' ')
  .trim();

const queryKey = q => String(q ?? '').toLowerCase().replace(/\s+/g, ' ').trim();

/** Pick Wikipedia language editions to query based on query characters (always includes English). */
function wikiLangsFor(query) {
  const q = String(query ?? '');
  const langs = [];
  if (/[ñ¿¡]/i.test(q)) langs.push('es');
  if (/[ãõç]/i.test(q)) langs.push('pt');
  if (/[äöüß]/i.test(q)) langs.push('de');
  if (/[àâçéèêëîïôùûüÿœ]/i.test(q) && !langs.length) langs.push('es', 'fr');
  if (!langs.includes('en')) langs.push('en');
  if (langs.length === 1 && /[áéíóú]/i.test(q)) langs.push('es', 'pt');
  return langs.slice(0, 2);
}

async function fetchJson(fetchImpl, url, signal, timeoutMs = 8000) {
  const timeout = AbortSignal.timeout(timeoutMs);
  const res = await fetchImpl(url, {
    method: 'GET',
    redirect: 'follow',
    headers: {
      accept: 'application/json',
      'user-agent': OPEN_API_UA,
    },
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function searchWikipedia(fetchImpl, query, maxResults, signal) {
  const langs = wikiLangsFor(query);
  const perLang = Math.max(3, Math.min(8, maxResults));
  const out = [];
  const seen = new Set();

  for (const lang of langs) {
    const url = `https://${lang}.wikipedia.org/w/api.php?` + new URLSearchParams({
      action: 'query',
      list: 'search',
      srsearch: query,
      srlimit: String(perLang),
      utf8: '1',
      format: 'json',
    }).toString();
    try {
      const data = await fetchJson(fetchImpl, url, signal);
      const hits = Array.isArray(data?.query?.search) ? data.query.search : [];
      for (const h of hits) {
        if (!h?.title) continue;
        const pageUrl = `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(String(h.title).replace(/ /g, '_'))}`;
        if (seen.has(pageUrl)) continue;
        seen.add(pageUrl);
        const snippet = stripHtml(h.snippet);
        out.push({
          url: pageUrl,
          title: `${h.title} — Wikipedia (${lang.toUpperCase()})`,
          ...(snippet ? { snippet } : {}),
          ...(h.timestamp ? { publishedAt: String(h.timestamp).slice(0, 10) } : {}),
        });
      }
      if (out.length >= maxResults) break;
    } catch {
      // Try next edition or OpenLibrary.
    }
  }
  return out;
}

async function searchOpenLibrary(fetchImpl, query, maxResults, signal) {
  const limit = Math.max(2, Math.min(6, maxResults));
  const url = `https://openlibrary.org/search.json?` + new URLSearchParams({
    q: query,
    limit: String(limit),
    fields: 'key,title,author_name,first_publish_year,publisher,subject',
  }).toString();
  try {
    const data = await fetchJson(fetchImpl, url, signal);
    const docs = Array.isArray(data?.docs) ? data.docs : [];
    const out = [];
    for (const d of docs) {
      if (!d?.key || !d?.title) continue;
      const authors = Array.isArray(d.author_name) ? d.author_name.slice(0, 3).join(', ') : '';
      const year = d.first_publish_year ? ` (${d.first_publish_year})` : '';
      const subjects = Array.isArray(d.subject) ? d.subject.slice(0, 4).join(', ') : '';
      const snippet = [
        authors ? `By ${authors}${year}.` : (year ? `First published${year}.` : ''),
        subjects ? `Topics: ${subjects}.` : '',
      ].filter(Boolean).join(' ');
      out.push({
        url: `https://openlibrary.org${d.key}`,
        title: `${d.title}${authors ? ` — ${authors}` : ''} (OpenLibrary)`,
        ...(snippet ? { snippet } : {}),
        ...(d.first_publish_year ? { publishedAt: String(d.first_publish_year) } : {}),
      });
    }
    return out;
  } catch {
    return [];
  }
}

/**
 * Official, zero-CAPTCHA open APIs search provider (Wikipedia + OpenLibrary).
 */
export function createOpenApisSearch({ fetch: fetchImpl = globalThis.fetch, now = Date.now } = {}) {
  const cache = new Map();
  return {
    id: 'strata-open-apis',
    available: () => typeof fetchImpl === 'function',
    async search(request, signal) {
      const query = String(request?.query ?? '').trim().slice(0, 400);
      if (!query) throw new SearchUnavailable('Type what to search for.', 'WEB_PROVIDER_ERROR');
      const want = Math.max(1, Math.min(12, Number(request?.maxResults) || 8));
      const key = queryKey(query);
      const hit = cache.get(key);
      if (hit && now() - hit.at < OPEN_CACHE_MS) {
        return { sources: hit.sources.slice(0, want), truncated: false };
      }

      const [wikiRes, olRes] = await Promise.allSettled([
        searchWikipedia(fetchImpl, query, want, signal),
        searchOpenLibrary(fetchImpl, query, Math.min(4, want), signal),
      ]);
      const wiki = wikiRes.status === 'fulfilled' ? wikiRes.value : [];
      const ol = olRes.status === 'fulfilled' ? olRes.value : [];
      const merged = [...wiki, ...ol];
      if (merged.length) {
        cache.set(key, { at: now(), sources: merged });
        if (cache.size > OPEN_CACHE_SIZE) cache.delete(cache.keys().next().value);
      }
      return { sources: merged.slice(0, want), truncated: false };
    },
  };
}

/**
 * Default built-in search for PolyStrata:
 * 1. Follows parent PolyStrata's polite DuckDuckGo -> Bing strategy first.
 * 2. Automatically falls back to robot-friendly official open JSON APIs (Wikipedia + OpenLibrary)
 *    if DuckDuckGo and Bing are rate-limited / CAPTCHA-blocked or return zero results.
 */
export function createBuiltinSmartSearch(deps = {}) {
  const primary = createDuckDuckGoSearch(deps);
  const openApis = createOpenApisSearch(deps);
  return {
    id: DDG_PROVIDER_ID,
    available: () => primary.available(),
    status: () => primary.status(),
    async search(request, signal) {
      let primaryError = null;
      try {
        const res = await primary.search(request, signal);
        if (Array.isArray(res?.sources) && res.sources.length > 0) return res;
      } catch (err) {
        if (err?.code === 'WEB_ABORTED') throw err;
        primaryError = err;
      }

      try {
        const openRes = await openApis.search(request, signal);
        if (Array.isArray(openRes?.sources) && openRes.sources.length > 0) {
          return openRes;
        }
      } catch {
        // Ignore open API failure and report primary error below.
      }

      if (primaryError) {
        if (primaryError.code === 'WEB_RATE_LIMITED') {
          throw new SearchUnavailable(
            `${primaryError.message} Do not open google.com or bing.com search pages in the browser (they trigger CAPTCHAs).`,
            'WEB_RATE_LIMITED',
            { cause: primaryError },
          );
        }
        throw primaryError;
      }
      return { sources: [], truncated: false };
    },
  };
}
