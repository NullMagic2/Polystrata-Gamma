import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createBuiltinSmartSearch, createOpenApisSearch } from '../server/web-search-open.mjs';
import {
  createBraveSearch,
  createConfiguredSearch,
  createSearxngSearch,
  createTavilySearch,
  DEFAULT_SEARXNG_URL,
} from '../server/web-search-keyed.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { buildProfile } from '../server/agent/profile.mjs';

const jsonRes = (obj, status = 200) => new Response(JSON.stringify(obj), {
  status,
  headers: { 'content-type': 'application/json' },
});

test('createBuiltinSmartSearch uses DDG -> Bing first, then falls back automatically to Wikipedia + OpenLibrary when blocked', async () => {
  const seen = [];
  const fakeFetch = async (url) => {
    const u = String(url);
    seen.push(u);
    if (u.includes('duckduckgo.com')) {
      return new Response('<html><div class="anomaly-modal">captcha</div></html>', { status: 202 });
    }
    if (u.includes('bing.com')) {
      return new Response('<html>captcha</html>', { status: 429 });
    }
    if (u.includes('wikipedia.org/w/api.php')) {
      return jsonRes({
        query: {
          search: [
            { title: 'Ángel Gracia', snippet: 'Promoter of <span>seawater</span> benefits.', timestamp: '2024-01-10T00:00:00Z' },
          ],
        },
      });
    }
    if (u.includes('openlibrary.org/search.json')) {
      return jsonRes({
        docs: [
          { key: '/works/OL123W', title: 'El poder curativo del agua de mar', author_name: ['Ángel Gracia'], first_publish_year: 2004 },
        ],
      });
    }
    return new Response('not found', { status: 404 });
  };

  let t = 1_000_000;
  const smart = createBuiltinSmartSearch({ fetch: fakeFetch, now: () => t, sleep: async ms => { t += ms; }, random: () => 0.5 });
  const out = await smart.search({ query: 'Ángel Grácia agua de mar', maxResults: 6 });

  assert.ok(seen.some(u => u.includes('duckduckgo.com')), 'tries parent Polystrata DDG first');
  assert.ok(seen.some(u => u.includes('bing.com')), 'tries Bing second');
  assert.ok(seen.some(u => u.includes('wikipedia.org/w/api.php')), 'falls back to Wikipedia JSON API');
  assert.ok(seen.some(u => u.includes('openlibrary.org/search.json')), 'falls back to OpenLibrary JSON API');
  assert.ok(out.sources.some(s => s.url.includes('wikipedia.org') && s.title.includes('Ángel Gracia')));
  assert.ok(out.sources.some(s => s.url === 'https://openlibrary.org/works/OL123W'));

  // When all sources (including open APIs) return empty / blocked, error tells agent not to open Google/Bing in browser
  const allBlocked = createBuiltinSmartSearch({
    fetch: async url => String(url).includes('duckduckgo.com')
      ? new Response('captcha', { status: 202 })
      : String(url).includes('bing.com')
        ? new Response('captcha', { status: 429 })
        : jsonRes({ query: { search: [] }, docs: [] }),
    now: () => t,
    sleep: async ms => { t += ms; },
    random: () => 0.5,
  });
  await assert.rejects(
    () => allBlocked.search({ query: 'obscure nonexistent xyz' }),
    /Do not open google\.com or bing\.com search pages/i,
  );
});

test('Tavily, Brave Search, and Local SearXNG providers use official zero-CAPTCHA JSON APIs', async () => {
  const calls = [];
  const fakeFetch = async (url, init) => {
    const u = String(url);
    calls.push({ url: u, method: init?.method ?? 'GET', headers: init?.headers ?? {}, body: init?.body });
    if (u === 'https://api.tavily.com/search') {
      return jsonRes({
        answer: 'Tavily direct summary',
        results: [{ url: 'https://tavily.example/a', title: 'Tavily A', content: 'Clean extracted text', published_date: '2026-01-01' }],
      });
    }
    if (u.startsWith('https://api.search.brave.com/res/v1/web/search')) {
      return jsonRes({
        web: { results: [{ url: 'https://brave.example/b', title: 'Brave B', description: 'Brave summary', extra_snippets: ['Extra'], page_age: '2026-02-02T12:00:00Z' }] },
      });
    }
    if (u.startsWith('http://127.0.0.1:8888/search?')) {
      return jsonRes({
        results: [{ url: 'https://searx.example/c', title: 'SearX C', content: 'Local metasearch snippet', publishedDate: '2026-03-03' }],
      });
    }
    return new Response('unexpected', { status: 500 });
  };

  const tavily = createTavilySearch({ key: 'tvly-test', fetch: fakeFetch });
  const tOut = await tavily.search({ query: 'polystrata', maxResults: 5 });
  assert.equal(tOut.content, 'Tavily direct summary');
  assert.equal(tOut.sources[0].url, 'https://tavily.example/a');
  assert.equal(tOut.sources[0].snippet, 'Clean extracted text');

  const brave = createBraveSearch({ key: 'BSA-test', fetch: fakeFetch });
  const bOut = await brave.search({ query: 'polystrata', maxResults: 5 });
  assert.equal(bOut.sources[0].url, 'https://brave.example/b');
  assert.match(bOut.sources[0].snippet, /Brave summary Extra/);
  assert.equal(calls.find(c => c.url.includes('brave.com')).headers['x-subscription-token'], 'BSA-test');

  const searx = createSearxngSearch({ url: DEFAULT_SEARXNG_URL, fetch: fakeFetch });
  const sOut = await searx.search({ query: 'polystrata', maxResults: 5 });
  assert.equal(sOut.sources[0].url, 'https://searx.example/c');
  assert.ok(calls.find(c => c.url.includes('127.0.0.1:8888/search')).url.includes('format=json'));

  // Configured router dynamically switches providers for visualBrowser (`browser_search`)
  let activeCfg = { provider: 'tavily', key: 'tvly-test' };
  const router = createConfiguredSearch(() => activeCfg, { fetch: fakeFetch });
  assert.equal((await router.search({ query: 'q' })).sources[0].url, 'https://tavily.example/a');
  activeCfg = { provider: 'brave', key: 'BSA-test' };
  assert.equal((await router.search({ query: 'q' })).sources[0].url, 'https://brave.example/b');
  activeCfg = { provider: 'searxng', url: 'http://127.0.0.1:8888' };
  assert.equal((await router.search({ query: 'q' })).sources[0].url, 'https://searx.example/c');
});

test('tools-settings and buildProfile support Tavily, Brave, and Local SearXNG cleanly', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-search-cfg-'));
  let stored = {};
  try {
    const tools = createAgentTools({ read: () => stored, write: v => { stored = v; }, dataDir: dir });

    let view = tools.update({ search: { provider: 'tavily', key: 'tvly-secret' } });
    assert.equal(view.search.provider, 'tavily');
    assert.equal(view.search.keySet, true);
    const pTavily = buildProfile({ local: [], connections: [], tools: tools.profileView() });
    assert.equal(pTavily.env.STRATA_SEARCH_KEY, 'tvly-secret');
    assert.match(pTavily.patch, /"searchProvider": "tavily"/);

    view = tools.update({ search: { provider: 'brave', key: 'bsa-secret' } });
    assert.equal(view.search.provider, 'brave');
    const pBrave = buildProfile({ local: [], connections: [], tools: tools.profileView() });
    assert.match(pBrave.patch, /"searchProvider": "brave"/);

    view = tools.update({ search: { provider: 'searxng', url: 'http://127.0.0.1:8088/' } });
    assert.equal(view.search.provider, 'searxng');
    assert.equal(view.search.url, 'http://127.0.0.1:8088');
    const pSearx = buildProfile({ local: [], connections: [], tools: tools.profileView() });
    assert.match(pSearx.patch, /"searchProvider": "searxng"/);
    assert.match(pSearx.patch, /"url": "http:\/\/127\.0\.0\.1:8088"/);
    assert.notEqual(pBrave.toolsSignature, pSearx.toolsSignature);

    assert.throws(() => tools.update({ search: { provider: 'searxng', url: 'ftp://bad.local' } }), /valid http/i);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('createOpenApisSearch caches repeated queries with zero duplicate fetches', async () => {
  let count = 0;
  const open = createOpenApisSearch({
    fetch: async url => {
      count++;
      if (String(url).includes('wikipedia.org')) {
        return jsonRes({ query: { search: [{ title: 'Seawater', snippet: 'Water from a sea.' }] } });
      }
      return jsonRes({ docs: [] });
    },
  });
  const first = await open.search({ query: 'seawater' });
  const before = count;
  const second = await open.search({ query: 'SEAWATER' });
  assert.equal(first.sources.length, 1);
  assert.deepEqual(second.sources, first.sources);
  assert.equal(count, before, 'cached query made zero extra HTTP requests');
});
