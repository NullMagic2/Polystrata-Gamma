import { closeSync, existsSync, mkdirSync, openSync, readdirSync, readSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, isAbsolute, join, resolve } from 'node:path';
import { isQwen4, isQwen4GgufBuild, qwen4BuildOfConfig } from './qwen4.mjs';
import { capture as captureUserArgs, merge as mergeUserArgs, setFlag as setUserFlag, stamped as stampedUserArgs } from './native-user-args.mjs';

const ABLITERATION_FILE = 'qwen3.8-flash-next-abliterated-lora.gguf';
const FLASH_NEXT = /^(?:swift-|coder-)?qwen3\.8-flash-next(?:-|$)/i;
export const DEFAULT_LORA_SCALE = 0.85;
export const MIN_LORA_SCALE = 0.0;
export const MAX_LORA_SCALE = 2.0;
export const LORA_FLAGS = Object.freeze({ file: '--lora', scale: '--lora-scale', scaled: '--lora-scaled' });

/** Default LoRA adapter folder beside the user's PolyStrata data folder. */
export function defaultLoraFolder(dataFolder = null) {
  if (typeof dataFolder === 'string' && dataFolder.trim()) {
    return join(dataFolder.trim(), 'lora-adapters');
  }
  const home = process.env.USERPROFILE ?? process.env.HOME ?? homedir();
  const pt = join(home, 'Documentos', 'Strata', 'lora-adapters');
  if (existsSync(pt) || existsSync(join(home, 'Documentos', 'Strata'))) return pt;
  return join(home, 'Documents', 'Strata', 'lora-adapters');
}

/** Friendly display name for a LoRA file: `Umbra-Adapter.gguf` -> `Umbra Adapter`. */
export function formatLoraName(filename) {
  const file = basename(String(filename ?? ''));
  if (file.toLowerCase() === ABLITERATION_FILE) return 'Abliteration adapter';
  const stem = file.replace(/\.gguf$/i, '');
  const clean = stem.replace(/[-_]+/g, ' ').replace(/\s+/g, ' ').trim();
  return clean || stem || 'LoRA Adapter';
}

/** Fast header peek of a GGUF v2/v3 file to confirm LoRA adapter metadata without reading weights. */
export function peekGgufLora(filePath) {
  let fd = -1;
  try {
    const st = statSync(filePath);
    if (!st.isFile() || st.size < 24) return { valid: false, sizeBytes: st.size };
    fd = openSync(filePath, 'r');
    const len = Math.min(st.size, 16384);
    const buf = Buffer.allocUnsafe(len);
    const got = readSync(fd, buf, 0, len, 0);
    if (got < 24) return { valid: false, sizeBytes: st.size };
    if (buf.readUInt32LE(0) !== 0x46554747) return { valid: false, sizeBytes: st.size };
    const version = buf.readUInt32LE(4);
    if (version !== 2 && version !== 3) return { valid: false, sizeBytes: st.size };
    const tensors = Number(buf.readBigUInt64LE(8));
    const kvCount = Number(buf.readBigUInt64LE(16));
    let off = 24;
    let generalType = null;
    let adapterType = null;
    let alpha = null;
    const readU32 = () => { if (off + 4 > got) return null; const v = buf.readUInt32LE(off); off += 4; return v; };
    const readU64 = () => { if (off + 8 > got) return null; const v = Number(buf.readBigUInt64LE(off)); off += 8; return v; };
    const readStr = () => {
      const n = readU64();
      if (n === null || n < 0 || off + n > got) return null;
      const s = buf.toString('utf8', off, off + n);
      off += n;
      return s;
    };
    const skipVal = (vt) => {
      if (vt === 0 || vt === 1 || vt === 7) { off += 1; return off <= got; }
      if (vt === 2 || vt === 3) { off += 2; return off <= got; }
      if (vt === 4 || vt === 5 || vt === 6) { off += 4; return off <= got; }
      if (vt === 10 || vt === 11 || vt === 12) { off += 8; return off <= got; }
      if (vt === 8) { const n = readU64(); if (n === null) return false; off += n; return off <= got; }
      if (vt === 9) {
        const et = readU32(); const cnt = readU64();
        if (et === null || cnt === null) return false;
        const fixed = { 0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8 }[et];
        if (fixed) { off += fixed * cnt; return off <= got; }
        for (let i = 0; i < cnt; i++) if (!skipVal(et)) return false;
        return true;
      }
      return false;
    };
    for (let i = 0; i < kvCount && off < got; i++) {
      const key = readStr();
      const vt = readU32();
      if (key === null || vt === null) break;
      if (key === 'general.type' && vt === 8) generalType = readStr();
      else if (key === 'adapter.type' && vt === 8) adapterType = readStr();
      else if (key === 'adapter.lora.alpha') {
        if (vt === 6 && off + 4 <= got) { alpha = buf.readFloatLE(off); off += 4; }
        else if (vt === 12 && off + 8 <= got) { alpha = buf.readDoubleLE(off); off += 8; }
        else if (vt === 4 && off + 4 <= got) { alpha = buf.readUInt32LE(off); off += 4; }
        else if (vt === 5 && off + 4 <= got) { alpha = buf.readInt32LE(off); off += 4; }
        else if (!skipVal(vt)) break;
      } else {
        if (!skipVal(vt)) break;
      }
    }
    const isLora = (generalType === null || generalType === 'adapter') && (adapterType === null || adapterType === 'lora');
    return { valid: isLora, sizeBytes: st.size, tensors, alpha: Number.isFinite(alpha) ? Math.round(alpha * 100) / 100 : null };
  } catch {
    return { valid: false, sizeBytes: 0 };
  } finally {
    if (fd >= 0) try { closeSync(fd); } catch {}
  }
}

/** Validate a user-supplied LoRA folder path. */
export function validateLoraFolder(input) {
  if (typeof input !== 'string' || !input.trim() || /[\r\n\0]/.test(input)) {
    throw new Error('Choose a valid folder path for LoRA adapters.');
  }
  const clean = input.trim();
  if (!isAbsolute(clean)) {
    throw new Error('Enter an absolute folder path for LoRA adapters.');
  }
  const resolved = resolve(clean);
  if (existsSync(resolved) && !statSync(resolved).isDirectory()) {
    throw new Error('Choose a folder, not a file, for LoRA adapters.');
  }
  return resolved;
}

/** Scan a LoRA adapter folder for `.gguf` LoRA files. */
export function scanLoraFolder(folder) {
  const clean = typeof folder === 'string' && folder.trim() ? resolve(folder.trim()) : defaultLoraFolder();
  if (!existsSync(clean)) {
    return { folder: clean, exists: false, adapters: [] };
  }
  let entries = [];
  try {
    entries = readdirSync(clean, { withFileTypes: true });
  } catch {
    return { folder: clean, exists: false, adapters: [] };
  }
  const adapters = [];
  for (const ent of entries) {
    if (!ent.isFile() && !ent.isSymbolicLink()) continue;
    if (!/\.gguf$/i.test(ent.name)) continue;
    const full = join(clean, ent.name);
    const meta = peekGgufLora(full);
    if (!meta.valid) continue;
    adapters.push({
      id: full,
      name: formatLoraName(ent.name),
      file: ent.name,
      path: full,
      sizeBytes: meta.sizeBytes,
      alpha: meta.alpha,
      tensors: meta.tensors ?? null,
    });
  }
  adapters.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }));
  return { folder: clean, exists: true, adapters };
}

/** Ensure the default LoRA folder exists if desired. */
export function ensureLoraFolder(folder) {
  const clean = validateLoraFolder(folder);
  if (!existsSync(clean)) mkdirSync(clean, { recursive: true });
  return clean;
}

/** Clamp and normalize a LoRA scale value (0.00 to 2.00). */
export function normalizeLoraScale(value, fallback = DEFAULT_LORA_SCALE) {
  if (value === null || value === undefined || value === '') return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) throw new Error('LoRA scale must be a number between 0 and 2.');
  if (n < MIN_LORA_SCALE || n > MAX_LORA_SCALE) {
    throw new Error(`LoRA scale must be between ${MIN_LORA_SCALE} and ${MAX_LORA_SCALE}.`);
  }
  return Math.round(n * 100) / 100;
}

/** Remove all GGUF LoRA CLI flags from an engine args array. */
export function withoutLoraFlags(args) {
  const list = (Array.isArray(args) ? args : []).map(String);
  const out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === LORA_FLAGS.file || list[i] === LORA_FLAGS.scale || list[i] === LORA_FLAGS.scaled) {
      if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++;
      continue;
    }
    out.push(list[i]);
  }
  return out;
}

/** Extract the saved LoRA selection `{ adapter, scale }` from a run config. */
export function loraConfigOf(config) {
  let adapter = typeof config?.lora_adapter === 'string' && config.lora_adapter.trim() && config.lora_adapter !== 'off'
    ? config.lora_adapter.trim()
    : null;
  let scale = Number.isFinite(Number(config?.lora_scale)) ? Number(config.lora_scale) : null;
  const args = Array.isArray(config?.args) ? config.args.map(String) : [];
  if (!adapter) {
    const at = args.indexOf(LORA_FLAGS.file);
    if (at >= 0 && typeof args[at + 1] === 'string' && !args[at + 1].startsWith('--')) adapter = args[at + 1];
    const scAt = args.indexOf(LORA_FLAGS.scaled);
    if (!adapter && scAt >= 0 && typeof args[scAt + 1] === 'string') {
      const idx = args[scAt + 1].lastIndexOf(':');
      if (idx > 0) {
        adapter = args[scAt + 1].slice(0, idx);
        const parsed = Number(args[scAt + 1].slice(idx + 1));
        if (scale === null && Number.isFinite(parsed)) scale = parsed;
      }
    }
  }
  if (scale === null) {
    const at = args.indexOf(LORA_FLAGS.scale);
    if (at >= 0 && Number.isFinite(Number(args[at + 1]))) scale = Number(args[at + 1]);
  }
  return {
    adapter,
    scale: scale !== null ? Math.max(MIN_LORA_SCALE, Math.min(MAX_LORA_SCALE, Math.round(scale * 100) / 100)) : DEFAULT_LORA_SCALE,
  };
}

/** Persist LoRA selection and CLI flags onto a run config cleanly (stamped into user_args). */
export function withLoraConfig(config, adapterPath, scaleInput) {
  const cleanAdapter = typeof adapterPath === 'string' && adapterPath.trim() && adapterPath.trim() !== 'off'
    ? adapterPath.trim()
    : null;
  const scale = normalizeLoraScale(scaleInput, loraConfigOf(config).scale);
  const active = !!cleanAdapter && scale > 0;
  if (active && !existsSync(cleanAdapter)) {
    throw new Error(`LoRA adapter file not found: ${cleanAdapter}`);
  }
  let user = captureUserArgs(config);
  for (const flag of [LORA_FLAGS.file, LORA_FLAGS.scale, LORA_FLAGS.scaled]) {
    user = setUserFlag(user, flag, null);
  }
  let args = withoutLoraFlags(config.args ?? []);
  const next = { ...config };
  if (cleanAdapter) {
    next.lora_adapter = cleanAdapter;
    next.lora_scale = scale;
  } else {
    delete next.lora_adapter;
    if (scaleInput !== undefined && scaleInput !== null) next.lora_scale = scale;
  }
  if (active) {
    user = setUserFlag(user, LORA_FLAGS.file, cleanAdapter);
    user = setUserFlag(user, LORA_FLAGS.scale, String(scale));
    args = [...args, LORA_FLAGS.file, cleanAdapter, LORA_FLAGS.scale, String(scale)];
  }
  next.args = args;
  return stampedUserArgs(next, user);
}

const supportsFlashLora = card => card.usable !== false && /gfx1100\b/.test(card.arch ?? card.name);

function selectedLoraCards(config, hardware) {
  const usable = (hardware?.gpus ?? []).filter(card => card.usable !== false);
  const selected = config.gpu ?? (usable.length === 1 ? usable[0].index : 0);
  const ids = [selected].flat().map(Number);
  return usable.filter(card => ids.includes(Number(card.index)));
}

export function flashNextDefault(adapters, hardware, root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
  if (!root || !existsSync(join(root, 'strata-flash-next')) ||
      !hardware?.gpus?.some(supportsFlashLora)) return null;
  return adapters.find(a => a.file.toLowerCase() === ABLITERATION_FILE && a.tensors === 202 && a.alpha === 2)?.path ?? null;
}

export function autoFlashNextLora(config, hardware) {
  // Turning an adapter off clears its path but keeps the chosen scale.
  if (!FLASH_NEXT.test(config.model_name) || config.gpu_none || (config.backend && config.backend !== 'hip') ||
      basename(config.exe ?? '') === 'strata-poly' || config.lora_adapter !== undefined ||
      config.lora_scale !== undefined || loraConfigOf(config).adapter) return false;
  const cards = selectedLoraCards(config, hardware);
  return cards.length > 0 && cards.every(supportsFlashLora);
}

/** Select the adapter-aware binary for the actual loader and card. */
export function routeLoraEngine(config, hardware, root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
  const {adapter, scale} = loraConfigOf(config);
  const poly = basename(config.exe ?? '') === 'strata-poly' && config.backend === 'hip';
  if ((!poly && (!adapter || scale <= 0)) || !root || config.gpu_none || (config.backend && config.backend !== 'hip')) return config;
  const cards = selectedLoraCards(config, hardware);
  if (!cards.length || !cards.every(supportsFlashLora)) return config;

  let binary;
  if (basename(config.exe ?? '') === 'strata-poly') binary = 'strata-poly';
  else if (isQwen4(config) && isQwen4GgufBuild(qwen4BuildOfConfig(config))) binary = 'strata';
  else if (FLASH_NEXT.test(config.model_name) || /^(swift-1\.5(?:-|$)|qwen3\.6-|ornith-1\.5-35b)/i.test(config.model_name ?? '')) binary = 'strata-flash-next';
  if (!binary || !existsSync(join(root, binary))) return config;
  return {...config, exe: join(root, binary)};
}

export function applyLoraLaunch(config, hardware, root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
  const { adapter, scale } = loraConfigOf(config);
  let args = withoutLoraFlags(config.args ?? []);
  // The launcher already captured hand edits before applying the resource
  // profile. Recapturing here would persist temporary RAM and cache flags.
  let user = config.user_args ?? [];
  for (const flag of [LORA_FLAGS.file, LORA_FLAGS.scale, LORA_FLAGS.scaled]) {
    user = setUserFlag(user, flag, null);
  }
  if (!adapter || scale <= 0) {
    const out = { ...routeLoraEngine(config, hardware, root), args };
    if (user.length) out.user_args = user;
    else delete out.user_args;
    return out;
  }
  if (!existsSync(adapter)) {
    throw new Error(`The selected LoRA adapter file is missing: ${adapter}`);
  }
  user = setUserFlag(user, LORA_FLAGS.file, adapter);
  user = setUserFlag(user, LORA_FLAGS.scale, String(scale));
  args = mergeUserArgs(args, user);
  const next = { ...config, args, user_args: user };
  const launch = routeLoraEngine(next, hardware, root);
  if (root && !['strata', 'strata-flash-next', 'strata-poly'].some(name => launch.exe === join(root, name))) {
    throw new Error('This model and GPU combination has no bundled in-memory LoRA loader. Choose Off or select a supported GGUF model.');
  }
  return launch;
}
