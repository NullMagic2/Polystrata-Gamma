import {createHash} from 'node:crypto';
import {constants,createReadStream} from 'node:fs';
import {access, lstat, readFile} from 'node:fs/promises';
import {spawn} from 'node:child_process';
import {dirname, join} from 'node:path';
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

// Poly's HIP installer omits its CUDA reader. Use the installed CPU tower
// for the Qwen4 builds whose projector and embedding width are known.
export function polyReaderKind(config) {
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
  if (!root || !engineDir || index<0 || !config.args[index+1] || kind!==polyReaderKind(config) || !kind)
    throw new Error('This engine has no picture reader.');
  const exe=join(engineDir,'strata-vision');
  await access(exe,constants.X_OK);
  const model=config.args[index+1];
  const manifest=JSON.parse(await readFile(join(packageRoot,'integrations/model-resources.json'),'utf8'));
  const {prefix,files:[pin]}=manifest[kind];
  let mmproj=join(dirname(model),pin.name);
  if (!await matchesReader(mmproj,pin,signal)) {
    mmproj=join(root,prefix,pin.name);
    if (!await matchesReader(mmproj,pin,signal)) {
      await fetchResources(root,[kind],signal,progress);
      if (!await matchesReader(mmproj,pin,signal)) throw new Error('File integrity check failed.');
    }
  }
  return {exe,model,mmproj,gpu:false,threads:4,max_tokens:config.vision?.max_tokens ?? 300,elastic:true};
}
