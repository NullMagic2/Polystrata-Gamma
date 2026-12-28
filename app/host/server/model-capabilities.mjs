/**
 * Generalized metadata-driven architecture and geometry registry.
 * Inspects binary GGUF headers and tensor metadata rather than relying on filenames.
 */
import {statSync} from 'node:fs';
import {resolve} from 'node:path';
import {readGGUF} from './gguf.mjs';
import {flagValue} from './native-user-args.mjs';

export const DIRECT_POLY_ARCHITECTURES = Object.freeze({
  nemochonk: {
    engine: 'maya-nemochonk',
    family: 'nemochonk',
    canonicalArch: 'nemochonk',
    title: 'NemoChonk Nano 95B A7B Preview',
    defaultContext: 32768,
    polyDraft: 'mtp',
  },
  'muse-glimmer': {
    engine: 'strata-poly',
    family: 'muse-glimmer',
    canonicalArch: 'muse-glimmer',
    title: 'Muse Glimmer 1.5',
    defaultContext: 32768,
    polyDraft: 'dflash2',
  },
  muse_glimmer: {
    engine: 'strata-poly',
    family: 'muse-glimmer',
    canonicalArch: 'muse-glimmer',
    title: 'Muse Glimmer 1.5',
    defaultContext: 32768,
    polyDraft: 'dflash2',
  },
  inkling2: {
    engine: 'strata-poly',
    family: 'inkling-poly',
    canonicalArch: 'inkling2',
    title: 'Inkling-2-Mini',
    defaultContext: 32768,
    polyDraft: 'mtp',
  },
  inkling2_loop: {
    engine: 'strata-poly',
    family: 'inkling-poly',
    canonicalArch: 'inkling2_loop',
    title: 'Inkling-2-Mini',
    defaultContext: 32768,
    polyDraft: 'mtp',
  },
  gemma4: {
    engine: 'strata-poly',
    family: 'gemma4',
    canonicalArch: 'gemma4',
    title: 'Gemma 4',
    defaultContext: 32768,
    polyDraft: 'mtp',
  },
  clover_moe: {
    engine: 'strata-poly',
    family: 'clover',
    canonicalArch: 'clover_moe',
    title: 'Clover MoE',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
  'glm5-next': {
    engine: 'strata-poly',
    family: 'glm',
    canonicalArch: 'glm5-next',
    title: 'GLM-5 Next',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
  glm5next: {
    engine: 'strata-poly',
    family: 'glm',
    canonicalArch: 'glm5next',
    title: 'GLM-5 Next',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
  glm_moe_dsa: {
    engine: 'strata-poly',
    family: 'glm',
    canonicalArch: 'glm_moe_dsa',
    title: 'GLM-5 Next',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
  deepseek4: {
    engine: 'strata-poly',
    family: 'deepseek',
    canonicalArch: 'deepseek4',
    title: 'DeepSeek v4',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
  deepseek_v2: {
    engine: 'strata-poly',
    family: 'deepseek',
    canonicalArch: 'deepseek_v2',
    title: 'DeepSeek v4',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
  lfm2moe: {
    engine: 'strata-poly',
    family: 'lfm25',
    canonicalArch: 'lfm2moe',
    title: 'LFM 2.5 MoE',
    defaultContext: 32768,
    polyDraft: 'mtp',
  },
  flint: {
    engine: 'strata-poly',
    family: 'flint',
    canonicalArch: 'flint',
    title: 'Flint',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
  kolibri1: {
    engine: 'strata-poly',
    family: 'kolibri',
    canonicalArch: 'kolibri1',
    title: 'Kolibri',
    defaultContext: 32768,
    polyDraft: 'mtp',
  },
  laguna: {
    engine: 'strata-poly',
    family: 'groot',
    canonicalArch: 'laguna',
    title: 'Laguna',
    defaultContext: 131072,
    polyDraft: 'mtp',
  },
});

export const HUB_ARCH_FAMILIES = Object.freeze({
  nemochonk: ['nemochonk'],
  'muse-glimmer': ['muse-glimmer'],
  muse_glimmer: ['muse-glimmer'],
  qwen4exp: ['qwen4-35b-a3b', 'thinkingcap-qwen4', 'qwen4-gsq', 'qwen', 'unsloth', 'swift', 'gyro', 'coder'],
  qwen35moe: ['qwen36', 'ornith', 'ornith122', 'tiel'],
  clover_moe: ['clover'],
  inkling2: ['inkling-2-mini', 'inkling-poly'],
  inkling2_loop: ['inkling-2-mini', 'inkling-poly'],
  gemma4: ['gemma4'],
  'glm5-next': ['glm'],
  glm5next: ['glm'],
  glm_moe_dsa: ['glm'],
  deepseek4: ['deepseek'],
  deepseek_v2: ['deepseek'],
  lfm2moe: ['lfm25'],
  flint: ['flint'],
  kolibri1: ['kolibri', 'minicpmv'],
  laguna: ['groot'],
  hy_v4_flash: ['hy4-flash'],
  qwen3vl_moe: [],
  qwen3moe: [],
  bailing_moe_v3: ['ling-3.2-air'],
});

function readTaggedScalarInt(head, key) {
  const tag = Buffer.from(key);
  let from = 0;
  while (from < head.length) {
    const pos = head.indexOf(tag, from);
    if (pos < 8) return undefined;
    from = pos + 1;
    if (head.readBigUInt64LE(pos - 8) !== BigInt(tag.length)) continue;
    const typeAt = pos + tag.length;
    if (typeAt + 8 > head.length) return undefined;
    const vtype = head.readUInt32LE(typeAt);
    const valAt = typeAt + 4;
    if (vtype === 4 && valAt + 4 <= head.length) return head.readUInt32LE(valAt);
    if (vtype === 5 && valAt + 4 <= head.length) return head.readInt32LE(valAt);
    if (vtype === 10 && valAt + 8 <= head.length) {
      const n = head.readBigUInt64LE(valAt);
      return n <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(n) : undefined;
    }
    if (vtype === 11 && valAt + 8 <= head.length) {
      const n = head.readBigInt64LE(valAt);
      return n <= BigInt(Number.MAX_SAFE_INTEGER) && n >= BigInt(Number.MIN_SAFE_INTEGER) ? Number(n) : undefined;
    }
  }
  return undefined;
}

/** Extract architecture and structural dimensions from a bounded GGUF prefix buffer. */
export function inspectGgufHeaderPrefix(head) {
  if (!Buffer.isBuffer(head) || head.length < 4 || !head.subarray(0, 4).equals(Buffer.from('GGUF'))) {
    return {validMagic: false};
  }
  const tag = Buffer.from('general.architecture');
  const pos = head.indexOf(tag);
  if (pos < 8 || head.readBigUInt64LE(pos - 8) !== BigInt(tag.length)) {
    return {validMagic: true, arch: undefined};
  }
  const type = pos + tag.length;
  if (type + 12 > head.length || head.readUInt32LE(type) !== 8) {
    return {validMagic: true, arch: undefined};
  }
  const len = Number(head.readBigUInt64LE(type + 4));
  if (!(len > 0 && type + 12 + len <= head.length)) {
    return {validMagic: true, arch: undefined};
  }
  const arch = head.toString('utf8', type + 12, type + 12 + len);
  const blockCount = readTaggedScalarInt(head, `${arch}.block_count`);
  const embeddingLength = readTaggedScalarInt(head, `${arch}.embedding_length`);
  const expertCount = readTaggedScalarInt(head, `${arch}.expert_count`);
  const contextLength = readTaggedScalarInt(head, `${arch}.context_length`);
  const nextnLayers = readTaggedScalarInt(head, `${arch}.nextn_predict_layers`);
  return {
    validMagic: true,
    arch,
    blockCount,
    embeddingLength,
    expertCount,
    contextLength,
    nextnLayers,
  };
}

/** Order candidate catalog families using actual GGUF structural geometry instead of filenames. */
export function candidatesForGgufHeader(info) {
  const arch = info?.arch;
  if (!arch || !Object.hasOwn(HUB_ARCH_FAMILIES, arch)) return [];
  if (arch === 'qwen4exp') {
    const netLayers = Number.isInteger(info.blockCount)
      ? info.blockCount - (Number.isInteger(info.nextnLayers) && info.nextnLayers > 0 ? info.nextnLayers : 0)
      : undefined;
    const isNemoChonk95B = netLayers === 40 && info.embeddingLength === 4096;
    if (isNemoChonk95B) {
      return ['nemochonk', 'qwen4-35b-a3b', 'thinkingcap-qwen4', 'qwen4-gsq'];
    }
    const isFlashNext = netLayers === 48 || info.expertCount === 512 || info.embeddingLength === 2048;
    const isQwen4_35B = netLayers === 40 || info.expertCount === 256 || info.embeddingLength === 2560;
    if (isFlashNext && !isQwen4_35B) {
      return ['qwen', 'unsloth', 'swift', 'gyro', 'coder', 'qwen4-35b-a3b', 'thinkingcap-qwen4'];
    }
    if (isQwen4_35B && !isFlashNext) {
      return ['qwen4-35b-a3b', 'thinkingcap-qwen4', 'qwen4-gsq', 'qwen', 'unsloth'];
    }
  }
  return HUB_ARCH_FAMILIES[arch];
}

const configGeometryCache = new Map();

/** Inspect a run configuration's primary GGUF metadata on disk (cached by inode + mtime). */
export function inspectConfigGguf(config) {
  if (!config || typeof config !== 'object') return null;
  const get = flag => flagValue(config.user_args, flag) ?? flagValue(config.args, flag);
  const raw = get('--native-dense-gguf') || get('--model') || get('--native') || config.custom_source;
  if (typeof raw !== 'string' || !raw.toLowerCase().endsWith('.gguf')) return null;
  try {
    const full = config.cwd ? resolve(config.cwd, raw) : resolve(raw);
    const st = statSync(full);
    if (!st.isFile()) return null;
    const key = [full, st.dev, st.ino, st.size, st.mtimeMs, st.ctimeMs].join(':');
    if (!configGeometryCache.has(key)) {
      if (configGeometryCache.size >= 128) {
        configGeometryCache.delete(configGeometryCache.keys().next().value);
      }
      const parsed = readGGUF(full);
      const m = parsed.metadata ?? {};
      const arch = m['general.architecture'];
      const nextn = Number(m[`${arch}.nextn_predict_layers`]) || 0;
      const rawBlocks = Number(m[`${arch}.block_count`]) || undefined;
      const blockCount = rawBlocks ? rawBlocks - nextn : undefined;
      configGeometryCache.set(key, {
        path: full,
        arch,
        blockCount,
        rawBlockCount: rawBlocks,
        embeddingLength: Number(m[`${arch}.embedding_length`]) || undefined,
        expertCount: Number(m[`${arch}.expert_count`]) || undefined,
        contextLength: Number(m[`${arch}.context_length`]) || undefined,
        hasMtpBlock: Boolean(parsed.hasMtpBlock),
        engramBytes: parsed.engramBytes,
      });
    }
    return configGeometryCache.get(key);
  } catch {
    return null;
  }
}

/** True when config represents the 40-layer Qwen4-35B-A3B shape (detected via GGUF geometry first). */
export function isQwen4_35BShape(config) {
  const geo = inspectConfigGguf(config);
  if (geo?.arch === 'qwen4exp') {
    if (geo.blockCount === 40 || geo.embeddingLength === 2560 || geo.expertCount === 256) return true;
    if (geo.blockCount === 48 || geo.embeddingLength === 2048 || geo.expertCount === 512) return false;
  }
  if (['qwen4-35b-a3b', 'thinkingcap-qwen4', 'qwen4-gsq'].includes(config?.base_family)) return true;
  return /^qwen4-35b-a3b-/i.test(String(config?.model_name ?? ''));
}

/** True when config represents the 48-layer Qwen3.8-Flash-Next shape (detected via GGUF geometry first). */
export function isFlashNextShape(config) {
  const geo = inspectConfigGguf(config);
  if (geo?.arch === 'qwen4exp') {
    if (geo.blockCount === 48 || geo.embeddingLength === 2048 || geo.expertCount === 512) return true;
    if (geo.blockCount === 40 || geo.embeddingLength === 2560 || geo.expertCount === 256) return false;
  }
  if (['qwen', 'unsloth', 'swift', 'gyro', 'coder'].includes(config?.base_family)) return true;
  return /^qwen3\.8-flash-next-/i.test(String(config?.model_name ?? ''));
}
