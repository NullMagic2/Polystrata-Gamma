import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { readGGUF } from '../server/gguf.mjs';
import { inspectLocalModel } from '../server/local-models.mjs';
import { candidatesForGgufHeader, inspectGgufHeaderPrefix } from '../server/model-capabilities.mjs';
import { validateNativeSettings } from '../server/native-settings.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const REPO = resolve(HERE, '../../..');

function encodeStr(text) {
  const bytes = Buffer.from(String(text), 'utf8');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(bytes.length));
  return Buffer.concat([len, bytes]);
}

function encodeKv(key, type, valBuf) {
  const t = Buffer.alloc(4);
  t.writeUInt32LE(type);
  return Buffer.concat([encodeStr(key), t, valBuf]);
}

function kvStr(key, val) {
  return encodeKv(key, 8, encodeStr(val));
}

function kvU32(key, val) {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(val >>> 0);
  return encodeKv(key, 4, b);
}

function kvStrArray(key, arr) {
  const hdr = Buffer.alloc(12);
  hdr.writeUInt32LE(8, 0);
  hdr.writeBigUInt64LE(BigInt(arr.length), 4);
  return encodeKv(key, 9, Buffer.concat([hdr, ...arr.map(encodeStr)]));
}

function writeSyntheticGguf(path, kvs, tensors = []) {
  const fullKvs = [
    ...kvs,
    kvStr('tokenizer.ggml.model', 'llama'),
    kvStrArray('tokenizer.ggml.tokens', ['<pad>', '<eos>', 'hello']),
  ];
  const hdr = Buffer.alloc(24);
  hdr.write('GGUF', 0, 'ascii');
  hdr.writeUInt32LE(3, 4);
  hdr.writeBigUInt64LE(BigInt(tensors.length), 8);
  hdr.writeBigUInt64LE(BigInt(fullKvs.length), 16);

  const tBufs = tensors.map(({ name, dims, type = 0, offset = 0 }) => {
    const nd = Buffer.alloc(4);
    nd.writeUInt32LE(dims.length);
    const dBuf = Buffer.alloc(8 * dims.length);
    dims.forEach((d, idx) => dBuf.writeBigUInt64LE(BigInt(d), idx * 8));
    const tail = Buffer.alloc(12);
    tail.writeUInt32LE(type, 0);
    tail.writeBigUInt64LE(BigInt(offset), 4);
    return Buffer.concat([encodeStr(name), nd, dBuf, tail]);
  });

  const body = Buffer.concat([hdr, ...fullKvs, ...tBufs]);
  const pad = (32 - (body.length % 32)) % 32;
  const full = Buffer.concat([body, Buffer.alloc(pad + 16384)]);
  writeFileSync(path, full);
  return full;
}

test('4D trailing-1-padded GGUF tensor dimensions normalize cleanly across JS and Python GGUF readers', t => {
  const dir = mkdtempSync(join(tmpdir(), 'poly-gguf-4d-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, 'abliterated-arbitrary-name.gguf');
  writeSyntheticGguf(
    file,
    [
      kvStr('general.architecture', 'muse-glimmer'),
      kvU32('muse-glimmer.block_count', 52),
      kvU32('muse-glimmer.embedding_length', 6656),
      kvU32('muse-glimmer.context_length', 262144),
    ],
    [
      { name: 'token_embd.weight', dims: [32, 64, 1, 1], type: 0, offset: 0 },
      { name: 'output_norm.weight', dims: [32, 1, 1, 1], type: 1, offset: 8192 },
      { name: 'blk.40.attn_q.weight', dims: [32, 32, 1, 1], type: 0, offset: 8320 },
      { name: 'per_layer_token_embd.weight', dims: [32, 16, 1, 1], type: 0, offset: 12416 },
    ]
  );

  const parsed = readGGUF(file);
  assert.equal(parsed.metadata['general.architecture'], 'muse-glimmer');
  assert.equal(parsed.metadata['muse-glimmer.block_count'], 52);
  assert.equal(parsed.metadata['muse-glimmer.embedding_length'], 6656);
  assert.equal(parsed.hasMtpBlock, false);
  // [32, 1, 1, 1] (type 1) is classified as rank-1 scalarTypes rather than rank-4 matrixTypes,
  // and [32, 16, 1, 1] per_layer_token_embd.weight is recognized as rank-2 engramBytes.
  assert.deepEqual(parsed.scalarTypes, [1]);
  assert.deepEqual(parsed.matrixTypes, [0]);
  assert.equal(parsed.engramBytes, 32 * 16 * 4);
});

test('Generalized metadata family detection identifies all families without filename regexes and preserves 4M SubQuad context', t => {
  const dir = mkdtempSync(join(tmpdir(), 'poly-families-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));

  const cases = [
    { arch: 'muse-glimmer', blocks: 52, embd: 6656, ctx: 262144, expected: 'muse-glimmer' },
    { arch: 'inkling2_loop', blocks: 30, embd: 2048, ctx: 4194304, expected: 'inkling-2-mini' },
    { arch: 'gemma4', blocks: 42, embd: 3584, ctx: 131072, expected: 'gemma4' },
    { arch: 'qwen35moe', blocks: 48, embd: 2048, ctx: 262144, expected: 'qwen36', experts: 256 },
    { arch: 'clover_moe', blocks: 48, embd: 2048, ctx: 131072, expected: 'clover', experts: 128 },
    { arch: 'glm_moe_dsa', blocks: 61, embd: 5120, ctx: 202752, expected: 'glm', experts: 256 },
    { arch: 'deepseek_v2', blocks: 61, embd: 7168, ctx: 163840, expected: 'deepseek', experts: 256 },
    { arch: 'lfm2moe', blocks: 32, embd: 2048, ctx: 131072, expected: 'lfm25', experts: 32 },
    { arch: 'flint', blocks: 36, embd: 3072, ctx: 131072, expected: 'flint' },
    { arch: 'kolibri1', blocks: 32, embd: 2560, ctx: 131072, expected: 'kolibri' },
    { arch: 'laguna', blocks: 40, embd: 4096, ctx: 131072, expected: 'groot' },
    { arch: 'qwen4exp', blocks: 40, embd: 4096, ctx: 262144, expected: 'nemochonk', experts: 128 },
    { arch: 'qwen4exp', blocks: 40, embd: 2560, ctx: 262144, expected: 'qwen4-35b-a3b', experts: 256 },
    { arch: 'qwen4exp', blocks: 48, embd: 2048, ctx: 262144, expected: 'qwen', experts: 512 },
  ];

  for (let i = 0; i < cases.length; i++) {
    const c = cases[i];
    const file = join(dir, `opaque-weight-blob-${i}.gguf`);
    const kvs = [
      kvStr('general.architecture', c.arch),
      kvU32(`${c.arch}.block_count`, c.blocks),
      kvU32(`${c.arch}.embedding_length`, c.embd),
      kvU32(`${c.arch}.context_length`, c.ctx),
    ];
    if (c.experts) kvs.push(kvU32(`${c.arch}.expert_count`, c.experts));
    const rawBuf = writeSyntheticGguf(file, kvs, [{ name: 'token_embd.weight', dims: [32, 64, 1, 1], type: 0, offset: 0 }]);

    const prefixInfo = inspectGgufHeaderPrefix(rawBuf);
    assert.equal(prefixInfo.arch, c.arch);
    assert.equal(prefixInfo.blockCount, c.blocks);
    assert.equal(prefixInfo.embeddingLength, c.embd);
    const cands = candidatesForGgufHeader(prefixInfo);
    assert.equal(cands[0], c.expected, `candidatesForGgufHeader[0] for ${c.arch} (${c.blocks}L, ${c.embd}D)`);

    const local = inspectLocalModel(file);
    assert.equal(local.variant.local.architecture, c.arch, `inspectLocalModel architecture for ${c.arch}`);
    if (c.ctx === 4194304) {
      assert.equal(local.variant.contextMax, 4194304);
    }
  }

  // Also verify Python poly_gguf.py + GGUFFile inspect 4D-padded arbitrary GGUFs cleanly from metadata alone.
  const inklingFile = join(dir, 'opaque-weight-blob-1.gguf');
  const outJson = execFileSync(
    'python3',
    [
      '-B',
      '-c',
      `import sys, json; from pathlib import Path; ` +
        `sys.path.insert(0, ${JSON.stringify(join(REPO, 'terminal/tools'))}); ` +
        `sys.path.insert(0, ${JSON.stringify(join(REPO, 'packaging/linux'))}); ` +
        `import poly_gguf; from gguf_reader import GGUFFile; ` +
        `md, spec = poly_gguf.inspect_gguf(Path(${JSON.stringify(join(REPO, 'terminal'))}), Path(${JSON.stringify(inklingFile)})); ` +
        `gf = GGUFFile(Path(${JSON.stringify(inklingFile)})); ` +
        `print(json.dumps({'arch': md['general.architecture'], 'family': spec['family'], 'ctx': md['inkling2_loop.context_length'], 'dims': list(gf.tensors[0].shape)}))`,
    ],
    { encoding: 'utf8' }
  );
  const info = JSON.parse(outJson.trim());
  assert.equal(info.arch, 'inkling2_loop');
  assert.equal(info.family, 'inkling-2-mini');
  assert.equal(info.ctx, 4194304);
  assert.deepEqual(info.dims, [32, 64]);
});

test('attention_mode validates cleanly and native-control.mjs carries concise <=10-line module header', () => {
  for (const mode of ['auto', 'standard', 'subquadratic']) {
    const res = validateNativeSettings({ attention_mode: mode }, {});
    assert.equal(res.attention_mode, mode);
  }
  assert.throws(() => validateNativeSettings({ attention_mode: 'quadratic-bogus' }, {}), /attention/i);

  const src = readFileSync(join(REPO, 'app/host/server/native-control.mjs'), 'utf8');
  const lines = src.split('\n');
  assert.ok(lines[0].startsWith('/**'), 'native-control.mjs starts with JSDoc module header');
  const endIdx = lines.findIndex(l => l.includes('*/'));
  assert.ok(endIdx >= 1 && endIdx < 10, `module header is ${endIdx + 1} lines (<= 10)`);
});
