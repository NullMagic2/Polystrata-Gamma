import {createHash} from 'node:crypto';
import {constants,createReadStream,existsSync} from 'node:fs';
import {access, lstat, readFile, realpath} from 'node:fs/promises';
import {spawn} from 'node:child_process';
import {basename, dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';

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
  if (nemoK(config) && !config.studio_mtp && (draft === 'mtp' || (draft === 'auto' && nemoHeadReady()))) kinds.push('nemoMtp');
  if ((config.arch === 'muse-glimmer' || config.arch === 'muse_glimmer') && (draft === 'dflash2' || (draft === 'auto' && museDflashReady()))) kinds.push('museDflash2');
  if (/^qwen4-35b-a3b-/i.test(name) && /(?:UD-|ud-|sc117)/i.test(name)) {
    const loop = values?.q4_loop ?? (config.qwen4_loop ? 'on' : 'off');
    if (loop !== 'off') kinds.push('q4loop');
    if (draft === 'dflash2' || (loop !== 'off' && draft !== 'off')) kinds.push('q4draft');
    if (loop === 'off' && (draft === 'mtp' || (draft !== 'off' && config.mtp !== false && config.qwen4_mtp_mode !== 'off' && config.qwen4_mtp))) kinds.push('mtp');
  }
  if (/^qwen3\.8-flash-next-/i.test(name) && (values?.flash_loop ?? config.flash_loop ?? 'off') !== 'off') {
    kinds.push('flashloop');
    if (draft !== 'off') kinds.push('flashdraft');
  }
  return fetchResources(root,kinds,signal,progress);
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
  if (/^thinkingcap-qwen4-35b-a3b-/i.test(config.model_name)) return 'thinkingcapVision';
  if (/^qwen4-35b-a3b-gsq-rco-/i.test(config.model_name)) return 'gsqVision';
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

// Includes pre-upgrade Hub installs, whose model_name is an opaque hf- id.
export function nemoK(config) {
  if (config.arch !== 'nemochonk' || config.backend !== 'hip') return false;
  if (config.nemo_k === true) return true;
  const i = config.args?.indexOf('--model') ?? -1;
  return i >= 0 && nemoKFile(config.args[i+1] ?? '');
}

function nemoHead(config) {
  if (config?.studio_mtp) return config.studio_mtp;
  const root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  return root && join(root, 'mtp-nemochonk-preview-07bc6cda.gguf');
}

export function nemoHeadReady(config) {
  const path = nemoHead(config);
  return !!path && existsSync(path);
}

function nemoEngine(cfg) {
  const dir = dirname(cfg.exe);
  return join(basename(dir) === 'maya-l' ? dir : join(dir,'maya-l'), 'maya-nemochonk');
}

export function configureNemoK(cfg) {
  if (!nemoK(cfg)) return;
  cfg.nemo_k = true;
  cfg.exe = nemoEngine(cfg);
  delete cfg.nemo_mtp;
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
