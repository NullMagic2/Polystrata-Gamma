/**
 * Robot-friendly search providers using official JSON APIs (zero CAPTCHAs):
 *   - Tavily (`tavily`, API key) — AI-agent search API with clean extracted snippets
 *   - Brave Search (`brave`, API key) — independent index JSON API
 *   - Local / Self-hosted SearXNG (`searxng`, URL, no key) — local metasearch JSON API
 *   - Exa (`exa`, API key)
 *   - Perplexity (`perplexity`, API key)
 *
 * Also exports `createConfiguredSearch(getConfig)` so `visualBrowser` (`browser_search`) uses the
 * exact same configured provider as the Harness `web_search` tool (falling back to the smart
 * built-in parent Polystrata DuckDuckGo -> Bing -> Wikipedia/OpenLibrary strategy by default).
 */
import { SearchUnavailable } from './web-search-ddg.mjs';
import { createBuiltinSmartSearch } from './web-search-open.mjs';

export const DEFAULT_SEARXNG_URL = 'http://127.0.0.1:8888';

const abortError = e => e?.name === 'AbortError';

async function call(service, url, options, signal, fetchImpl = globalThis.fetch) {
  let res;
  try { res = await fetchImpl(url, { ...options, redirect: 'error', ...(signal ? { signal } : {}) }); }
  catch (error) {
    if (abortError(error)) throw new SearchUnavailable('The search was cancelled.', 'WEB_ABORTED', { cause: error });
    throw new SearchUnavailable(`The search could not reach ${service}. Check the internet connection and try again.`, 'WEB_PROVIDER_ERROR', { cause: error });
  }
  if (!res.ok) {
    let detail = '';
    try { const body = await res.json(); detail = typeof body.error === 'string' ? body.error : body.error?.message ?? body.message ?? body.detail ?? ''; } catch { /* not JSON */ }
    if (res.status === 401 || res.status === 403) throw new SearchUnavailable(`${service} did not accept the key. Check it in Settings, Tools.`, 'WEB_PROVIDER_ERROR');
    if (res.status === 429) throw new SearchUnavailable(`${service} says there have been too many searches. Try again in a minute.`, 'WEB_RATE_LIMITED');
    throw new SearchUnavailable(`${service} could not search (error ${res.status}).${detail ? ' ' + String(detail).slice(0, 200) : ''}`, 'WEB_PROVIDER_ERROR');
  }
  try { return await res.json(); }
  catch (error) { throw new SearchUnavailable(`${service} sent an answer that could not be read.`, 'WEB_PROVIDER_ERROR', { cause: error }); }
}

export function normalizeSearxngUrl(raw) {
  const value = String(raw ?? '').trim().replace(/\/+$/, '');
  if (!value) return DEFAULT_SEARXNG_URL;
  let parsed;
  try { parsed = new URL(value); } catch { return null; }
  if (!/^https?:$/.test(parsed.protocol) || parsed.username || parsed.password) return null;
  return parsed.href.replace(/\/+$/, '').replace(/\/search$/i, '');
}

export function createTavilySearch({ key, fetch: fetchImpl = globalThis.fetch }) {
  return {
    id: 'tavily',
    available: () => typeof key === 'function' ? !!key() : !!key,
    async search(request, signal) {
      const apiKey = typeof key === 'function' ? key() : key;
      const body = await call('Tavily', 'https://api.tavily.com/search', {
        method: 'POST',
        headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({
          api_key: apiKey,
          query: request.query,
          search_depth: 'basic',
          include_answer: true,
          max_results: Math.max(1, Math.min(20, Number(request.maxResults) || 8)),
        }),
      }, signal, fetchImpl);
      const sources = (Array.isArray(body.results) ? body.results : []).flatMap(r => {
        if (!r?.url) return [];
        const snippet = String(r.content ?? r.snippet ?? '').trim();
        return [{
          url: r.url,
          ...(r.title ? { title: r.title } : {}),
          ...(snippet ? { snippet } : {}),
          ...(r.published_date ? { publishedAt: r.published_date } : {}),
        }];
      });
      return { ...(body.answer ? { content: String(body.answer) } : {}), sources, truncated: false };
    },
  };
}

export function createBraveSearch({ key, fetch: fetchImpl = globalThis.fetch }) {
  return {
    id: 'brave',
    available: () => typeof key === 'function' ? !!key() : !!key,
    async search(request, signal) {
      const apiKey = typeof key === 'function' ? key() : key;
      const count = Math.max(1, Math.min(20, Number(request.maxResults) || 8));
      const url = `https://api.search.brave.com/res/v1/web/search?${new URLSearchParams({ q: String(request.query ?? ''), count: String(count) })}`;
      const body = await call('Brave Search', url, {
        method: 'GET',
        headers: { 'x-subscription-token': apiKey, accept: 'application/json' },
      }, signal, fetchImpl);
      const rawResults = Array.isArray(body?.web?.results) ? body.web.results : [];
      const sources = rawResults.flatMap(r => {
        if (!r?.url) return [];
        const extras = Array.isArray(r.extra_snippets) ? r.extra_snippets.slice(0, 1) : [];
        const snippet = [r.description, ...extras].filter(Boolean).map(s => String(s).trim()).join(' ').trim();
        return [{
          url: r.url,
          ...(r.title ? { title: r.title } : {}),
          ...(snippet ? { snippet } : {}),
          ...(r.page_age ? { publishedAt: String(r.page_age).slice(0, 10) } : {}),
        }];
      });
      return { sources, truncated: false };
    },
  };
}

export function createSearxngSearch({ url = DEFAULT_SEARXNG_URL, fetch: fetchImpl = globalThis.fetch } = {}) {
  const resolveBase = () => normalizeSearxngUrl(typeof url === 'function' ? url() : url) ?? DEFAULT_SEARXNG_URL;
  return {
    id: 'searxng',
    available: () => Boolean(resolveBase()),
    async search(request, signal) {
      const base = resolveBase();
      const endpoint = `${base}/search?${new URLSearchParams({ q: String(request.query ?? ''), format: 'json' })}`;
      let res;
      try {
        const timeout = AbortSignal.timeout(15_000);
        res = await fetchImpl(endpoint, {
          method: 'GET',
          redirect: 'follow',
          headers: { accept: 'application/json', 'user-agent': 'PolyStrata/0.2' },
          signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
        });
      } catch (error) {
        if (abortError(error)) throw new SearchUnavailable('The search was cancelled.', 'WEB_ABORTED', { cause: error });
        throw new SearchUnavailable(`Could not reach local SearXNG at ${base}. Make sure SearXNG is running and JSON format is enabled in its settings.yml.`, 'WEB_PROVIDER_ERROR', { cause: error });
      }
      if (!res.ok) {
        throw new SearchUnavailable(`SearXNG at ${base} returned HTTP ${res.status}. Make sure \`formats: [html, json]\` is enabled in SearXNG settings.yml.`, 'WEB_PROVIDER_ERROR');
      }
      let body;
      try { body = await res.json(); }
      catch (error) { throw new SearchUnavailable(`SearXNG at ${base} did not return JSON. Enable \`json\` under \`search.formats\` in settings.yml.`, 'WEB_PROVIDER_ERROR', { cause: error }); }
      const want = Math.max(1, Math.min(20, Number(request.maxResults) || 8));
      const rawResults = Array.isArray(body?.results) ? body.results : [];
      const sources = rawResults.slice(0, want).flatMap(r => {
        if (!r?.url) return [];
        const snippet = String(r.content ?? r.snippet ?? '').trim();
        return [{
          url: r.url,
          ...(r.title ? { title: r.title } : {}),
          ...(snippet ? { snippet } : {}),
          ...(r.publishedDate ? { publishedAt: String(r.publishedDate).slice(0, 10) } : {}),
        }];
      });
      return { sources, truncated: false };
    },
  };
}

export function createExaSearch({ key, fetch: fetchImpl = globalThis.fetch }) {
  return {
    id: 'exa',
    available: () => typeof key === 'function' ? !!key() : !!key,
    async search(request, signal) {
      const apiKey = typeof key === 'function' ? key() : key;
      const body = await call('Exa', 'https://api.exa.ai/search', {
        method: 'POST',
        headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ query: request.query, type: 'auto', contents: { highlights: { highlightsPerUrl: 1 } }, ...(request.maxResults ? { numResults: request.maxResults } : {}) }),
      }, signal, fetchImpl);
      const sources = (body.results ?? []).flatMap(r => {
        const snippet = (r.highlights ?? []).find(h => String(h).trim());
        return snippet === undefined ? [] : [{ url: r.url, ...(r.title ? { title: r.title } : {}), snippet, ...(r.publishedDate ? { publishedAt: r.publishedDate } : {}) }];
      });
      return { sources, truncated: false };
    },
  };
}

export function createPerplexitySearch({ key, fetch: fetchImpl = globalThis.fetch }) {
  return {
    id: 'perplexity',
    available: () => typeof key === 'function' ? !!key() : !!key,
    async search(request, signal) {
      const apiKey = typeof key === 'function' ? key() : key;
      const body = await call('Perplexity', 'https://api.perplexity.ai/chat/completions', {
        method: 'POST',
        headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ model: 'sonar', max_tokens: 1024, messages: [{ role: 'user', content: request.query }] }),
      }, signal, fetchImpl);
      const content = body.choices?.[0]?.message?.content;
      const sources = body.search_results !== undefined
        ? body.search_results.map(r => ({ url: r.url, ...(r.title ? { title: r.title } : {}), ...(r.snippet ? { snippet: r.snippet } : {}), ...(r.date ? { publishedAt: r.date } : {}) }))
        : (body.citations ?? []).map(url => ({ url }));
      return { ...(content ? { content } : {}), sources, truncated: false };
    },
  };
}

/**
 * Dynamic search router used by the Visual Browser (`browser_search`) so it always honors the
 * person's configured Settings -> Tools -> Web search service instead of hardcoding DuckDuckGo.
 */
export function createConfiguredSearch(getConfig, deps = {}) {
  const builtin = createBuiltinSmartSearch(deps);
  return {
    id: 'strata-configured-search',
    available: () => true,
    async search(request, signal) {
      const cfg = (typeof getConfig === 'function' ? getConfig() : getConfig) ?? {};
      const provider = cfg.provider ?? 'builtin';
      const key = String(cfg.key ?? '').trim();
      const url = cfg.url;
      if (provider === 'tavily' && key) return createTavilySearch({ key, ...deps }).search(request, signal);
      if (provider === 'brave' && key) return createBraveSearch({ key, ...deps }).search(request, signal);
      if (provider === 'exa' && key) return createExaSearch({ key, ...deps }).search(request, signal);
      if (provider === 'perplexity' && key) return createPerplexitySearch({ key, ...deps }).search(request, signal);
      if (provider === 'searxng') return createSearxngSearch({ url: url || DEFAULT_SEARXNG_URL, ...deps }).search(request, signal);
      return builtin.search(request, signal);
    },
  };
}
