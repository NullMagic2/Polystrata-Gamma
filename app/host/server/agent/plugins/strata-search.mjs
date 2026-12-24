/**
 * Registers the app's web search with the Harness's web seam (`ctx.web`), in place of the Harness's own backends that all need a service key.
 *
 *   config.provider   'duckduckgo' (default, no key: parent Polystrata polite DDG -> Bing + official Wikipedia/OpenLibrary open APIs fallback),
 *                     'searxng' (local/self-hosted SearXNG JSON API at config.url),
 *                     'tavily', 'brave', 'exa', or 'perplexity' (the person's own key, read from config.keyEnv).
 *
 * The profile pins `web.searchProvider` to the id registered here, so a second usable backend cannot make the choice ambiguous.
 * Plain ESM, loaded by absolute path like strata-gate.mjs; its only imports are the app's own search modules next to the host.
 */
import { createDuckDuckGoSearch } from '../../web-search-ddg.mjs';
import { createBuiltinSmartSearch } from '../../web-search-open.mjs';
import { createBraveSearch, createExaSearch, createPerplexitySearch, createSearxngSearch, createTavilySearch, DEFAULT_SEARXNG_URL } from '../../web-search-keyed.mjs';

export const name = 'strata-web-search';
export const inject = ['web'];

export function apply(ctx, config = {}) {
  const keyOf = () => (config.keyEnv ? process.env[config.keyEnv] ?? '' : '');
  // Tests only (the bridge option `searchMock`): the same search code on a pretend web, so nothing leaves the machine.
  const pretend = config.mock === 'offline' ? { fetch: async () => { throw new TypeError('fetch failed'); } } : config.mock === 'limited' ? { fetch: async url => new Response('<html>please verify you are human: captcha</html>', { status: /duckduckgo/.test(String(url)) ? 202 : 429 }) } : null;
  const provider = pretend ? createDuckDuckGoSearch(pretend)
    : config.provider === 'tavily' ? createTavilySearch({ key: keyOf })
    : config.provider === 'brave' ? createBraveSearch({ key: keyOf })
    : config.provider === 'searxng' ? createSearxngSearch({ url: config.url || DEFAULT_SEARXNG_URL })
    : config.provider === 'exa' ? createExaSearch({ key: keyOf })
    : config.provider === 'perplexity' ? createPerplexitySearch({ key: keyOf })
    : createBuiltinSmartSearch();
  ctx.web.registerSearchProvider(provider);
}
