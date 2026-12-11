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
  if (!kinds.length) return;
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
