import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build } from 'esbuild';
import { checkHeader, hubSelection, inspectHub } from '../server/hugging-face.mjs';
import { inspectLocalModel } from '../server/local-models.mjs';
import { configureMuseDflash, polyReaderKind } from '../server/model-resources.mjs';
import { studioLibrary, studioModels } from '../server/studio-models.mjs';
import { POLY_FAMILIES } from '../server/polystrata-bridge.mjs';

function makeMinimalGguf(arch = 'muse-glimmer') {
  const parts = [];
  const pushU32 = v => { const b = Buffer.alloc(4); b.writeUInt32LE(v, 0); parts.push(b); };
  const pushU64 = v => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); parts.push(b); };
  const pushStr = s => { const b = Buffer.from(s, 'utf8'); pushU64(b.length); parts.push(b); };
  parts.push(Buffer.from('GGUF'));
  pushU32(3); // version
  pushU64(1); // tensor count
  pushU64(4); // kv count
  // 1. general.architecture
  pushStr('general.architecture'); pushU32(8); pushStr(arch);
  // 2. general.name
  pushStr('general.name'); pushU32(8); pushStr('Muse-Glimmer-1.5-30B');
  // 3. tokenizer.ggml.model
  pushStr('tokenizer.ggml.model'); pushU32(8); pushStr('gpt2');
  // 4. tokenizer.ggml.tokens (array of 1 string)
  pushStr('tokenizer.ggml.tokens'); pushU32(9); pushU32(8); pushU64(1); pushStr('hello');
  // Tensor info: token_embd.weight [4] F32 at offset 0
  pushStr('token_embd.weight'); pushU32(1); pushU64(4); pushU32(0); pushU64(0);
  const head = Buffer.concat(parts);
  const pad = (32 - (head.length % 32)) % 32;
  return Buffer.concat([head, Buffer.alloc(pad + 16)]);
}

test('Muse Glimmer 1.5 GGUF architecture is accepted by header check, local importer, and Unsloth Studio discovery', async () => {
  assert.ok(POLY_FAMILIES.has('muse-glimmer'));
  const gguf = makeMinimalGguf('muse-glimmer');
  assert.equal(checkHeader(gguf), 'muse-glimmer');

  const dir = mkdtempSync(join(tmpdir(), 'muse-glimmer-test-'));
  try {
    const studioDir = join(dir, '.unsloth', 'studio', 'models');
    mkdirSync(studioDir, { recursive: true });
    const file = join(studioDir, 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf');
    writeFileSync(file, gguf);

    const inspected = inspectLocalModel(file);
    assert.equal(inspected.variant.local.architecture, 'muse-glimmer');

    const discovered = await studioModels({ home: dir, env: {} });
    assert.equal(discovered.length, 1);
    assert.equal(discovered[0].arch, 'muse-glimmer');

    const rows = await studioLibrary(async () => ({ file_set_status: 'unsupported' }), { home: dir, env: {} });
    assert.equal(rows.length, 1);
    assert.equal(rows[0].base_family, 'muse-glimmer');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Hugging Face inspectHub and hubSelection accept Muse Glimmer when strata-poly is bundled', async () => {
  const gguf = makeMinimalGguf('muse-glimmer');
  const rev = 'a'.repeat(40);
  const sha = 'b'.repeat(64);
  const path = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
  const fetcher = async (url) => {
    if (String(url).includes('/api/models/')) {
      return new Response(JSON.stringify({
        sha: rev,
        private: false,
        gated: false,
        siblings: [{ rfilename: path, size: gguf.length, lfs: { sha256: sha, size: gguf.length } }],
      }), { status: 200, headers: { 'content-type': 'application/json' } });
    }
    return new Response(gguf, {
      status: 206,
      headers: { 'content-range': `bytes 0-${gguf.length - 1}/${gguf.length}` },
    });
  };
  const polyCatalog = {
    families: [
      { family: 'qwen', available: true, sizes: [{ model: 'q4_k_m' }] },
      { family: 'gemma4', available: true, sizes: [{ model: 'q4_k_m', polyEngine: true }] },
    ],
  };
  const checked = await inspectHub({ repo: 'unsloth/Muse-Glimmer-1.5-30B-GGUF', revision: rev, path }, polyCatalog, fetcher, undefined, true);
  assert.equal(checked.info.status, 'likely');
  assert.equal(checked.info.family, 'muse-glimmer');
  assert.equal(checked.info.arch, 'muse-glimmer');
  assert.equal(checked.file.arch, 'muse-glimmer');

  const noPolyCatalog = {
    families: [{ family: 'qwen', available: true, sizes: [{ model: 'q4_k_m' }] }],
  };
  const rejected = await inspectHub({ repo: 'unsloth/Muse-Glimmer-1.5-30B-GGUF', revision: rev, path }, noPolyCatalog, fetcher, undefined, true);
  assert.equal(rejected.info.status, 'unsupported');

  const selection = await hubSelection(
    {},
    { dir: '/tmp/hf-abcdef', paths: ['/tmp/hf-abcdef/' + path], name: path, repo: 'unsloth/Muse-Glimmer-1.5-30B-GGUF', file: checked.file },
    AbortSignal.timeout(5000),
    polyCatalog,
  );
  assert.equal(selection.family, 'muse-glimmer');
  assert.match(selection.model, /^hf-[0-9a-f]{16}$/);
  assert.equal(selection.context, 32768);
  assert.equal(selection.kv, 'int8');
  assert.equal(selection.custom_label, 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL');
});

test('installed Muse Glimmer custom build appears in nativeCatalogModels and is selectable', async () => {
  const out = await build({
    stdin: { contents: "export * from './src/lib/native-catalog';", resolveDir: process.cwd() },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    loader: { '.json': 'json' },
  });
  const { nativeCatalogModels, installedCatalog } = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
  const baseFamilies = [
    { family: 'qwen', title: 'Qwen3.8-Flash-Next', about: '', experimental: false, images: true, sizes: [{ id: 'q2_0', model: 'Q2_0', about: '', download_gb: 10, ram_needed_gb: 12, experts_gb: 9, on_this_pc: null, installed: false }] },
  ];
  const installedRows = [
    {
      model: 'muse-glimmer-hf-872f3f43db6aa275',
      custom: true,
      display_name: 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL',
      base_family: 'muse-glimmer',
      base_model: 'hf-872f3f43db6aa275',
      custom_bytes: 16 * 1024 ** 3,
      ready: true,
    },
  ];
  const groups = nativeCatalogModels(baseFamilies, installedRows);
  const muse = groups.find(g => g.family === 'muse-glimmer');
  assert.ok(muse, 'Muse Glimmer 1.5 group must exist');
  assert.equal(muse.title, 'Muse Glimmer 1.5');
  assert.equal(muse.sizes.length, 1);
  assert.equal(muse.sizes[0].id, 'muse-glimmer-hf-872f3f43db6aa275');
  assert.equal(muse.sizes[0].polyEngine, true);
  assert.equal(muse.sizes[0].polyDraft, 'dflash2');
  assert.equal(muse.sizes[0].images, true);
  assert.equal(muse.sizes[0].imagesCapable, true);
  assert.equal(muse.sizes[0].displayName, 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL');
  const loadable = installedCatalog(groups, new Set(['muse-glimmer-hf-872f3f43db6aa275']));
  assert.equal(loadable.length, 1);
  assert.equal(loadable[0].family, 'muse-glimmer');
});

test('Muse Glimmer exposes museVision reader and DFlash2 draft configuration', () => {
  assert.equal(polyReaderKind({ arch: 'muse-glimmer', backend: 'hip' }), 'museVision');
  const dir = mkdtempSync(join(tmpdir(), 'muse-df2-'));
  const prev = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  try {
    process.env.POLYSTRATA_QWEN4_DFLASH2_DIR = dir;
    const dfDir = join(dir, 'muse-glimmer-dflash2');
    mkdirSync(dfDir, { recursive: true });
    writeFileSync(join(dfDir, 'config.json'), '{}');
    writeFileSync(join(dfDir, 'model.safetensors'), 'stub');

    const cfgOn = { arch: 'muse-glimmer', args: ['--model', '/tmp/m.gguf'], drafting: 'dflash2' };
    configureMuseDflash(cfgOn);
    assert.ok(cfgOn.args.includes('--draft-model'));
    assert.ok(cfgOn.args.includes(join(dfDir, 'model.safetensors')));
    assert.equal(cfgOn.vram_elastic, true);

    const cfgOff = { arch: 'muse-glimmer', args: ['--model', '/tmp/m.gguf', '--draft-model', '/tmp/old'], drafting: 'off' };
    configureMuseDflash(cfgOff);
    assert.ok(!cfgOff.args.includes('--draft-model'));
    assert.ok(cfgOff.args.includes('--no-draft'));
  } finally {
    if (prev === undefined) delete process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
    else process.env.POLYSTRATA_QWEN4_DFLASH2_DIR = prev;
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Muse Glimmer exposes four native effort levels and defaults to Medium', async () => {
  const { MUSE_EFFORT_MENU, isMuseGlimmer, museEffortLabel, museEffortWord } = await import('../server/muse-glimmer-effort.mjs');
  const { buildProfile, effortOf } = await import('../server/agent/profile.mjs');
  assert.deepEqual(MUSE_EFFORT_MENU, ['Low', 'Medium', 'High', 'X-High']);
  assert.deepEqual([undefined, 'Off', 'Low', 'Medium', 'High', 'Max', 'X-High'].map(museEffortLabel),
    ['Medium', 'Low', 'Low', 'Medium', 'High', 'X-High', 'X-High']);
  assert.equal(isMuseGlimmer({ arch: 'qwen4exp', modelId: 'thinkingcap-qwen4' }), false);
  for (const local of [{ arch: 'muse-glimmer', modelId: 'custom-glimmer' }, { modelId: 'muse-glimmer-hf-872f3f43db6aa275' }]) {
    assert.ok(isMuseGlimmer(local));
    const profile = buildProfile({ local: [{ id: 'test', baseUrl: 'http://localhost:1/v1', context: 65536, ...local }] });
    const entries = JSON.parse(profile.patch.slice(profile.patch.indexOf('\n') + 1));
    const providers = entries.find(e => e.id === 'llm-pi-ai').config.providers;
    const efforts = Object.values(providers)[0].models[0].reasoningEfforts;
    for (const [label, expected] of [['Low', 'low'], ['Medium', 'medium'], ['High', 'high'], ['X-High', 'xhigh']]) {
      assert.equal(efforts[effortOf(label)], expected);
      assert.equal(museEffortWord(label), expected);
    }
  }
});

test('Muse Glimmer defaults vision max_tokens to 2048 and native-control omits --prompt-cache-spread for strata-poly', async () => {
  const { readFileSync } = await import('node:fs');
  const mrSrc = readFileSync(new URL('../server/model-resources.mjs', import.meta.url), 'utf8');
  assert.match(mrSrc, /if\s*\(muse\)\s*return\s*\{[^}]*max_tokens:\s*config\.vision\?\.max_tokens\s*\?\?\s*2048\b/);

  const ncSrc = readFileSync(new URL('../server/native-control.mjs', import.meta.url), 'utf8');
  assert.match(ncSrc, /if\(!isNativeStrata\(launch\)&&!isPolyConfig\(launch\)&&Array\.isArray\(launch\.args\)\)/);
  assert.match(ncSrc, /else if\(isPolyConfig\(launch\)&&Array\.isArray\(launch\.args\)\)\{\s*launch\.args=withoutPromptCacheSpread\(launch\.args\);/);
});

test('readGGUF normalizes 4D trailing-1 padded tensor shapes and avoids false MTP detection on 52-layer Muse Glimmer', async () => {
  const { readGGUF } = await import('../server/gguf.mjs');
  const parts = [];
  const pushU32 = v => { const b = Buffer.alloc(4); b.writeUInt32LE(v, 0); parts.push(b); };
  const pushU64 = v => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); parts.push(b); };
  const pushStr = s => { const b = Buffer.from(s, 'utf8'); pushU64(b.length); parts.push(b); };
  parts.push(Buffer.from('GGUF'));
  pushU32(3);
  pushU64(3); // tensors
  pushU64(2); // kv
  pushStr('general.architecture'); pushU32(8); pushStr('muse-glimmer');
  pushStr('muse-glimmer.block_count'); pushU32(4); pushU32(52);
  // 1) token_embd.weight [256, 4, 1, 1] Q8_0 (type 8, 32*34 -> 1024 elems = 1088 bytes, offset 0)
  pushStr('token_embd.weight'); pushU32(4); pushU64(256); pushU64(4); pushU64(1); pushU64(1); pushU32(8); pushU64(0);
  // 2) output_norm.weight [256, 1, 1, 1] F32 (type 0, 1024 bytes, offset 1088)
  pushStr('output_norm.weight'); pushU32(4); pushU64(256); pushU64(1); pushU64(1); pushU64(1); pushU32(0); pushU64(1088);
  // 3) blk.40.attn_q.weight [256, 2, 1, 1] IQ4_XS (type 23, 2 blocks * 136 = 272 bytes, offset 2112)
  pushStr('blk.40.attn_q.weight'); pushU32(4); pushU64(256); pushU64(2); pushU64(1); pushU64(1); pushU32(23); pushU64(2112);
  const head = Buffer.concat(parts);
  const pad = (32 - (head.length % 32)) % 32;
  const dir = mkdtempSync(join(tmpdir(), 'muse-4d-gguf-'));
  try {
    const file = join(dir, 'Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf');
    writeFileSync(file, Buffer.concat([head, Buffer.alloc(pad + 2112 + 272)]));
    const info = readGGUF(file);
    assert.equal(info.tokenEmbdType, 8);
    assert.deepEqual(info.scalarTypes, [0]);
    assert.deepEqual(info.matrixTypes, [23]);
    assert.equal(info.hasMtpBlock, false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
