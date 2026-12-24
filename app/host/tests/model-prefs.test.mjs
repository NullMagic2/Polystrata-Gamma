import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));

async function loadModelPrefs() {
  const result = await build({
    entryPoints: [here('../src/lib/model-prefs.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

function fakeStorage() {
  const map = new Map();
  return {
    map,
    get length() { return map.size; },
    key: (i) => [...map.keys()][i] ?? null,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: (k) => { map.delete(k); },
  };
}

const FAMILIES = [
  {
    family: 'qwen38-flash',
    sizes: [{ id: 'qwen38-flash-q4', model: 'q4_0', files_on_disk: true }],
  },
  {
    family: 'nemochonk',
    sizes: [{ id: 'nemochonk-nano-95b', model: 'ud-q4_k_xl', files_on_disk: true }],
  },
  {
    family: 'muse-glimmer',
    sizes: [{ id: 'muse-glimmer-30b', model: 'ud-q4_k_xl', files_on_disk: true }],
  },
];

test('pickInitialModel prioritizes loaded > lastLoaded > remembered over families[0] (Qwen3.8)', async () => {
  const { pickInitialModel } = await loadModelPrefs();
  const readyIds = new Set(['qwen38-flash-q4', 'nemochonk-nano-95b', 'muse-glimmer-30b']);

  const fromLastLoaded = pickInitialModel(FAMILIES, {
    loadedModelId: null,
    lastLoadedModelId: 'nemochonk-nano-95b',
    rememberedModelId: 'muse-glimmer-30b',
    readyIds,
    recommendation: { family: 'qwen38-flash', model: 'q4_0' },
  });
  assert.equal(fromLastLoaded.family.family, 'nemochonk');
  assert.equal(fromLastLoaded.size.id, 'nemochonk-nano-95b');
  assert.equal(fromLastLoaded.matchedRemembered, true);

  const fromRemembered = pickInitialModel(FAMILIES, {
    loadedModelId: null,
    lastLoadedModelId: null,
    rememberedModelId: 'muse-glimmer-30b',
    readyIds,
    recommendation: { family: 'qwen38-flash', model: 'q4_0' },
  });
  assert.equal(fromRemembered.family.family, 'muse-glimmer');
  assert.equal(fromRemembered.size.id, 'muse-glimmer-30b');
  assert.equal(fromRemembered.matchedRemembered, true);

  const fromLoaded = pickInitialModel(FAMILIES, {
    loadedModelId: 'muse-glimmer-30b',
    lastLoadedModelId: 'nemochonk-nano-95b',
    rememberedModelId: 'qwen38-flash-q4',
    readyIds,
  });
  assert.equal(fromLoaded.family.family, 'muse-glimmer');
  assert.equal(fromLoaded.size.id, 'muse-glimmer-30b');
  assert.equal(fromLoaded.matchedRemembered, true);

  // Fallback when nothing remembered: picks installed/recommended rather than crashing
  const fallback = pickInitialModel(FAMILIES, {
    loadedModelId: null,
    lastLoadedModelId: 'nonexistent-model',
    rememberedModelId: null,
    readyIds: new Set(['muse-glimmer-30b']),
  });
  assert.equal(fallback.family.family, 'muse-glimmer');
  assert.equal(fallback.matchedRemembered, false);
});

test('model-prefs persists selected model, UI prefs, and per-model settings in localStorage', async () => {
  const prev = globalThis.localStorage;
  globalThis.localStorage = fakeStorage();
  try {
    const {
      rememberSelectedModel,
      readRememberedModel,
      rememberModelsUiPrefs,
      readModelsUiPrefs,
      rememberPerModelChoices,
      readPerModelChoices,
    } = await loadModelPrefs();

    rememberSelectedModel('nemochonk-nano-95b', 'nemochonk');
    assert.deepEqual(readRememberedModel(), { modelId: 'nemochonk-nano-95b', family: 'nemochonk' });

    rememberModelsUiPrefs({ expert: true, profile: 'performance' });
    rememberModelsUiPrefs({ multiple: true });
    assert.deepEqual(readModelsUiPrefs(), { expert: true, profile: 'performance', multiple: true });

    rememberPerModelChoices('nemochonk-nano-95b', { context: 131072, kv: 'int8', drafting: 'dflash2' });
    rememberPerModelChoices('nemochonk-nano-95b', { vision: 'off', lowRam: 'disk' });
    assert.deepEqual(readPerModelChoices('nemochonk-nano-95b'), {
      context: 131072,
      kv: 'int8',
      drafting: 'dflash2',
      vision: 'off',
      lowRam: 'disk',
    });

    // Bounded to 32 entries
    for (let i = 0; i < 40; i++) {
      rememberPerModelChoices(`model-${i}`, { context: 32768 + i });
    }
    assert.equal(readPerModelChoices('model-0'), null);
    assert.deepEqual(readPerModelChoices('model-39'), { context: 32768 + 39 });
  } finally {
    if (prev === undefined) delete globalThis.localStorage;
    else globalThis.localStorage = prev;
  }
});
