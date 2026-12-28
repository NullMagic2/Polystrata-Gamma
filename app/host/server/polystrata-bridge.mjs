/** Keep PolyStrata's additional model families and installer behind the new GUI. */
import { spawn } from 'node:child_process';
import { dirname, join } from 'node:path';
import { createInterface } from 'node:readline';
export const POLY_FAMILIES = new Set(['glm','deepseek','lfm25','flint','clover','gemma4','tiel','minicpmv','kolibri','groot','ornith122','qwen4-gsq','thinkingcap-qwen4','nemochonk','nemochonk-uncensored','nemochonk-maya','muse-glimmer','inkling-poly']);
export const isPolyConfig = config => /(?:^|[\\/])(?:strata-poly|maya-nemochonk)(?:\.exe)?$/i.test(String(config?.exe ?? ''));

export function createPolyBridge(installDir, { env = process.env, log = () => {} } = {}) {
  const root = env.POLYSTRATA_ROOT;
  let child = null, sequence = 0, pending = new Map();
  function start() {
    if (child) return;
    child = spawn(join(root, 'python/bin/python3'), ['-u', join(dirname(root), 'integrations/polystrata_bridge.py'), root, installDir()],
      { env: { ...env, PYTHONNOUSERSITE: '1', PYTHONDONTWRITEBYTECODE: '1' }, stdio: ['pipe','pipe','pipe'] });
    createInterface({ input: child.stdout }).on('line', line => {
      let answer; try { answer = JSON.parse(line); } catch { return; }
      const call = pending.get(answer.id); if (!call) return;
      pending.delete(answer.id); clearTimeout(call.timer);
      answer.error ? call.reject(new Error(answer.error)) : call.resolve(answer.result);
    });
    child.stderr.on('data', data => log(String(data)));
    child.on('exit', () => { child = null; for (const call of pending.values()) { clearTimeout(call.timer); call.reject(new Error('PolyStrata installer stopped.')); } pending.clear(); });
    child.on('error', error => { for (const call of pending.values()) { clearTimeout(call.timer); call.reject(error); } pending.clear(); child = null; });
  }
  return {
    available: !!root,
    call(name, args = {}) {
      if (!root) return Promise.reject(new Error('PolyStrata runtime is not bundled.'));
      start();
      return new Promise((resolve, reject) => { const id = ++sequence; const timer = setTimeout(() => { pending.delete(id); reject(new Error('PolyStrata installer did not answer.')); }, 120000); pending.set(id, { resolve, reject, timer }); child.stdin.write(JSON.stringify({ id, name, args }) + '\n'); });
    },
    async catalog(base) {
      if (!root) return base;
      const extra = await this.call('strata_models');
      return { ...base, families: [...base.families, ...(extra.families ?? []).filter(f => POLY_FAMILIES.has(f.family)).map(f => ({ ...f, feed: true, title: f.title + ' · PolyStrata' }))] };
    },
    close() { child?.stdin.end(); child?.kill(); child = null; },
  };
}
