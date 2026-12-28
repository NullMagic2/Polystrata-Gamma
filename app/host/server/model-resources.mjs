import {createHash} from 'node:crypto';
import {constants,createReadStream,existsSync,statSync} from 'node:fs';
import {access, lstat, readFile, realpath} from 'node:fs/promises';
import {spawn} from 'node:child_process';
import {basename, dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {readGGUF} from './gguf.mjs';
import {isFlashNextShape, isQwen4_35BShape} from './model-capabilities.mjs';

const packageRoot = dirname(dirname(dirname(fileURLToPath(import.meta.url))));

/** Move legacy bundled resource references to the person's separate cache. */
export function relocateModelResources(config) {
  const root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  if (!root || !process.env.POLYSTRATA_LOCAL_PACKAGE) return config;
  const bundled = join(packageRoot, 'engines/qwen4-dflash2') + '/';
  function move(value) {
    if (typeof value === 'string' && value.startsWith(bundled)) return join(root, value.slice(bundled.length));
    if (Array.isArray(value)) return value.map(move);
    if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, move(item)]));
    return value;
  }
  const out = move(config);
  if (out.backend === 'hip') out.lib_dirs = [...new Set([...(out.lib_dirs ?? []), join(root, 'rocm/lib')])];
  return out;
}

/** Fetch only the resources the person's selected model features require. */
export async function prepareModelResources(config, values, {signal, progress = () => {}} = {}) {
  const root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  if (!process.env.POLYSTRATA_LOCAL_PACKAGE || !root || config.backend !== 'hip') return;
  const name = config.model_name ?? '';
  const draft = values?.drafting ?? config.drafting ?? 'auto';
  const kinds = ['gpu'];
  const autoNemoMtp = [];
  if (nemoK(config) && !config.studio_mtp && !nemoBuiltInMtp(config)) {
    if (draft === 'mtp' || (draft === 'auto' && nemoHeadReady(config))) kinds.push('nemoMtp');
    else if (draft === 'auto' && process.env.STRATA_OFFLINE !== '1') autoNemoMtp.push('nemoMtp');
  }
  if ((config.arch === 'muse-glimmer' || config.arch === 'muse_glimmer') && (draft === 'dflash2' || (draft === 'auto' && museDflashReady()))) kinds.push('museDflash2');
  if (isQwen4_35BShape(config) && (config.custom || /(?:UD-|ud-|sc117)/i.test(name))) {
    const loop = values?.q4_loop ?? (config.qwen4_loop ? 'on' : 'off');
    if (loop !== 'off') kinds.push('q4loop');
    if (draft === 'dflash2' || (loop !== 'off' && draft !== 'off')) kinds.push('q4draft');
    if (loop === 'off' && (draft === 'mtp' || (draft !== 'off' && config.mtp !== false && config.qwen4_mtp_mode !== 'off' && config.qwen4_mtp))) kinds.push('mtp');
  }
  if (isFlashNextShape(config) && (values?.flash_loop ?? config.flash_loop ?? 'off') !== 'off') {
    kinds.push('flashloop');
    if (draft !== 'off') kinds.push('flashdraft');
  }
  await fetchResources(root,kinds,signal,progress);
  if (autoNemoMtp.length) {
    await fetchResources(root,autoNemoMtp,signal,progress).catch(() => {
      /* Auto falls back cleanly without MTP when offline or unreachable. */
    });
  }
}

async function fetchResources(root,kinds,signal,progress) {
  await new Promise((resolve, reject) => {
    const child = spawn(join(packageRoot, 'control/python/bin/python3'),
      ['-B', join(packageRoot, 'integrations/gamma_model_resources.py'), packageRoot, root, ...kinds],
      {signal, stdio:['ignore','pipe','pipe']});
    let errorText = '';
    let failure;
    child.stdout.on('data', data => {
      for (const line of String(data).trim().split('\n')) {
        try { const row = JSON.parse(line); progress(row); } catch { /* Converter text is kept in its log. */ }
      }
    });
    child.stderr.on('data', data => { errorText = (errorText + data).slice(-3000); });
    child.on('error', error => { failure = error; });
    child.on('close', code => code === 0 ? resolve() : reject(failure ?? new Error(errorText || 'Model resource preparation stopped.')));
  });
}

// Maya-L has an embedded encoder. Muse Glimmer uses bundled strata-vision-muse (GPU/CPU + elastic). Supported Qwen4 builds use the separate CPU reader.
export function polyReaderKind(config) {
  if (nemoK(config)) return 'nemoVision';
  if (config.arch === 'muse-glimmer' || config.arch === 'muse_glimmer') return 'museVision';
  if (config.backend !== 'hip' || config.arch !== 'qwen4exp') return;
  if (config.base_family === 'thinkingcap-qwen4' || /^thinkingcap-qwen4-35b-a3b-/i.test(config.model_name)) return 'thinkingcapVision';
  if (config.base_family === 'qwen4-gsq' || /^qwen4-35b-a3b-gsq-rco-/i.test(config.model_name)) return 'gsqVision';
}

const checkedReaders = new Map();
async function matchesReader(path, pin, signal) {
  const st = await lstat(path,{bigint:true}).catch(()=>null);
  if (!st?.isFile() || st.size!==BigInt(pin.bytes)) return false;
  const id=[st.dev,st.ino,st.size,st.mtimeNs,st.ctimeNs,pin.sha256].join(':');
  if (checkedReaders.get(path)===id) return true;
  const digest=createHash('sha256');
  for await (const chunk of createReadStream(path,{signal,highWaterMark:1024*1024})) digest.update(chunk);
  if (digest.digest('hex')!==pin.sha256) return false;
  checkedReaders.set(path,id);
  return true;
}

export async function preparePolyReader(config,kind,engineDir,{signal,progress=()=>{}}={}) {
  const root=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  const index=config.args?.indexOf('--model') ?? -1;
  if (!root || (!engineDir && kind!=='nemoVision' && kind!=='museVision') || index<0 || !config.args[index+1] || kind!==polyReaderKind(config) || !kind)
    throw new Error('This engine has no picture reader.');
  const embedded=kind==='nemoVision';
  const muse=kind==='museVision';
  const exe=embedded ? nemoEngine(config) : muse ? join(dirname(config.exe),'strata-vision-muse') : join(engineDir,'strata-vision');
  await access(exe,constants.X_OK);
  const model=config.args[index+1];
  const manifest=JSON.parse(await readFile(join(packageRoot,'integrations/model-resources.json'),'utf8'));
  const {prefix,files:[pin]}=manifest[kind];
  let mmproj=join(root,prefix,pin.name);
  const local=join(dirname(model),pin.name);
  // Studio snapshots symlink to a Hub blob, often one level above the shards.
  // Verify its contents against the model pin before handing the path to the reader.
  const candidates=(embedded || muse) ? [local,join(dirname(dirname(model)),pin.name)] : [local];
  for (const path of candidates) {
    const target=(embedded || muse) ? await realpath(path).catch(()=>null) : path;
    if (target && await matchesReader(target,pin,signal)) {
      mmproj=target;
      break;
    }
  }
  if (!await matchesReader(mmproj,pin,signal)) {
    await fetchResources(root,[kind],signal,progress);
    if (!await matchesReader(mmproj,pin,signal)) throw new Error('File integrity check failed.');
  }
  if (embedded) return {exe,model,mmproj,gpu:true,embedded:true};
  if (muse) return {exe,model,mmproj,gpu:true,threads:8,max_tokens:config.vision?.max_tokens ?? 2048,elastic:true,elastic_idle_s:120};
  return {exe,model,mmproj,gpu:false,threads:4,max_tokens:config.vision?.max_tokens ?? 300,elastic:true};
}

export function nemoKFile(name) {
  return /(?:^|[-_.])(?:UD-Q[48]_K_XL|Q4_K(?:_[MS])?|Q6_K)(?:[.-]|$)/i.test(basename(name));
}

// Maya-L 1.2.35-gamma GPU + CPU MoE kernels support F32/Q8_0/Q4_K/Q6_K/BF16
// token_embd, F32/Q8_0/Q2_K/Q3_K/Q4_K/Q6_K/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS/BF16/MXFP4
// dense matrices, and Q2_K/Q3_K/Q4_K/Q6_K/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS/MXFP4
// routed experts, regardless of custom GGUF filenames.
const MAYA_L_TOKEN_EMBD_TYPES = new Set([0, 8, 12, 14, 30]);
const MAYA_L_MATRIX_TYPES = new Set([0, 8, 10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 30, 39]);
const MAYA_L_EXPERT_TYPES = new Set([10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 39]);
const MAYA_L_SCALAR_TYPES = new Set([0, 1, 8, 10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 30, 39]);
const nemoKGgufCache = new Map();

export function nemoKGgufInfo(modelPath, cwd) {
  if (!modelPath || typeof modelPath !== 'string' || !modelPath.toLowerCase().endsWith('.gguf')) return {compatible: false, hasMtpBlock: false};
  let first;
  try {
    first = cwd ? resolve(cwd, modelPath) : resolve(modelPath);
    const st = statSync(first);
    if (!st.isFile()) return {compatible: false, hasMtpBlock: false};
    const key = [first, st.dev, st.ino, st.size, st.mtimeMs, st.ctimeMs].join(':');
    if (nemoKGgufCache.has(key)) return nemoKGgufCache.get(key);
    const split = first.match(/-00001-of-(\d{5})\.gguf$/i);
    const count = split ? Number(split[1]) : 1;
    if (!Number.isInteger(count) || count < 1 || count > 64) return {compatible: false, hasMtpBlock: false};
    let sawExperts = false, hasMtpBlock = false, ok = true;
    for (let i = 1; i <= count; i++) {
      const part = i === 1 ? first : first.slice(0, -split[0].length) + split[0].replace('00001', String(i).padStart(5, '0'));
      const info = readGGUF(part);
      if (info.metadata?.['general.architecture'] && info.metadata['general.architecture'] !== 'nemochonk') { ok = false; break; }
      if (!info.tensorTypes?.length) { ok = false; break; }
      if (info.tokenEmbdType !== undefined && !MAYA_L_TOKEN_EMBD_TYPES.has(info.tokenEmbdType)) { ok = false; break; }
      if (info.matrixTypes?.some(t => !MAYA_L_MATRIX_TYPES.has(t))) { ok = false; break; }
      if (info.scalarTypes?.some(t => !MAYA_L_SCALAR_TYPES.has(t))) { ok = false; break; }
      if (info.expertTypes?.length) {
        if (info.expertTypes.some(t => !MAYA_L_EXPERT_TYPES.has(t))) { ok = false; break; }
        sawExperts = true;
      }
      if (info.hasMtpBlock) hasMtpBlock = true;
    }
    const result = {compatible: ok && sawExperts, hasMtpBlock};
    if (nemoKGgufCache.size >= 128) nemoKGgufCache.delete(nemoKGgufCache.keys().next().value);
    nemoKGgufCache.set(key, result);
    return result;
  } catch {
    return {compatible: false, hasMtpBlock: false};
  }
}

export function nemoKGguf(modelPath, cwd) {
  return nemoKGgufInfo(modelPath, cwd).compatible;
}

export function nemoBuiltInMtp(config) {
  if (config?.nemo_builtin_mtp === true || /^nemochonk-maya-/i.test(String(config?.model_name ?? ''))) return true;
  if (config?.arch !== 'nemochonk') return false;
  const i = config.args?.indexOf('--model') ?? -1;
  const model = i >= 0 ? (config.args[i + 1] ?? '') : '';
  return !!model && nemoKGgufInfo(model, config.cwd).hasMtpBlock;
}

export function isUnmigratedNemoK(config) {
  if (config?.arch !== 'nemochonk' || config?.backend !== 'hip') return false;
  if (config.nemo_k === true || basename(dirname(String(config.exe ?? ''))) === 'maya-l') return false;
  const i = config.args?.indexOf('--model') ?? -1;
  const model = i >= 0 ? (config.args[i + 1] ?? '') : '';
  if (!model || nemoKFile(model)) return false;
  return nemoKGguf(model, config.cwd);
}

// Includes pre-upgrade Hub installs, whose model_name is an opaque hf- id or custom filename.
export function nemoK(config) {
  if (config?.arch !== 'nemochonk' || config?.backend !== 'hip') return false;
  if (config.nemo_k === true || /^nemochonk-maya-/i.test(String(config?.model_name ?? ''))) return true;
  const i = config.args?.indexOf('--model') ?? -1;
  if (i < 0) return false;
  const model = config.args[i + 1] ?? '';
  return nemoKFile(model) || nemoKGguf(model, config.cwd);
}

function nemoHead(config) {
  if (config?.studio_mtp) return config.studio_mtp;
  const root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  return root && join(root, 'mtp-nemochonk-preview-07bc6cda.gguf');
}

export function nemoHeadReady(config) {
  if (nemoBuiltInMtp(config)) return true;
  const path = nemoHead(config);
  return !!path && existsSync(path);
}

function nemoEngine(cfg) {
  const dir = dirname(cfg.exe);
  return join(basename(dir) === 'maya-l' ? dir : join(dir,'maya-l'), 'maya-nemochonk');
}

export function configureNemoK(cfg) {
  if (!nemoK(cfg)) return;
  if (isUnmigratedNemoK(cfg) && cfg.drafting === 'off' && cfg.mtp === false) {
    cfg.drafting = 'auto';
    cfg.mtp = true;
  }
  cfg.nemo_k = true;
  cfg.exe = nemoEngine(cfg);
  delete cfg.nemo_mtp;
  if (nemoBuiltInMtp(cfg)) return;
  if (cfg.drafting === 'mtp' || (cfg.drafting === 'auto' && nemoHeadReady(cfg))) {
    if (!nemoHeadReady(cfg)) throw new Error('NemoChonk MTP download is incomplete.');
    cfg.nemo_mtp = nemoHead(cfg);
  }
}

export function museDflashPath() {
  const root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  return root && join(root, 'muse-glimmer-dflash2', 'model.safetensors');
}

export function museDflashReady() {
  const path = museDflashPath();
  return !!path && existsSync(path) && existsSync(join(dirname(path), 'config.json'));
}

export function configureMuseDflash(cfg) {
  if (cfg.arch !== 'muse-glimmer' && cfg.arch !== 'muse_glimmer') return;
  const stripDraft = list => {
    if (!Array.isArray(list)) return list;
    const out = [];
    for (let i = 0; i < list.length; i++) {
      if (list[i] === '--draft-model') { i++; continue; }
      if (list[i] === '--no-draft') continue;
      out.push(list[i]);
    }
    return out;
  };
  cfg.args = stripDraft(cfg.args ?? []);
  if (cfg.vram_elastic === undefined) cfg.vram_elastic = true;
  if (cfg.backend === 'hip') {
    const env = {...(cfg.env ?? {})};
    if (env.STRATA_HIP_FAST_DEC === undefined && process.env.STRATA_HIP_FAST_DEC === undefined) env.STRATA_HIP_FAST_DEC = '1';
    if (env.STRATA_RDNA_KQ_ALL === undefined && process.env.STRATA_RDNA_KQ_ALL === undefined) env.STRATA_RDNA_KQ_ALL = '1';
    cfg.env = env;
  }
  if (cfg.drafting === 'dflash2' || (cfg.drafting === 'auto' && museDflashReady())) {
    if (!museDflashReady()) throw new Error('Muse Glimmer DFlash2 drafter download is incomplete.');
    cfg.args.push('--draft-model', museDflashPath());
    cfg.mtp = true;
  } else {
    cfg.args.push('--no-draft');
    cfg.mtp = false;
  }
}
