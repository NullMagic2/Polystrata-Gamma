import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { standardPreset } from '../server/agent/preset.mjs';
import { manualDecision } from '../server/agent/plugins/strata-gate.mjs';

const preview = fileURLToPath(new URL('../../../packaging/linux/polystrata-preview', import.meta.url));
const skip = process.platform !== 'linux' || !process.env.STRATA_HARNESS_DIR ||
  !existsSync('/usr/bin/xvfb-run') ? 'Requires Linux, Xvfb and STRATA_HARNESS_DIR' : false;

test('GUI preview uses the normal shell approval and only appears with shell and file tools on Linux', () => {
  const prompt = (platform, ...disabled) => standardPreset({ platform, off: new Set(disabled) })
    .plugins.find(p => p.id === 'persona').config.prefix;
  assert.match(prompt('linux'), /polystrata-preview.*read_image/);
  for (const other of [prompt('darwin'), prompt('win32'), prompt('linux','shell'), prompt('linux','files')])
    assert.doesNotMatch(other, /polystrata-preview/);
  assert.equal(manualDecision({ name: 'bash', arguments: { command: 'polystrata-preview -- ./gui' } }).kind, 'ask');
});

test('private preview refuses missing windows and early exits', { skip, timeout: 15000 }, () => {
  for (const [cmd, reason] of [[['/bin/true'], /exited before capture/], [['/bin/sleep', '5'], /No visible window/]]) {
    const result = spawnSync(preview, ['--wait', '0.1', '--timeout', '1', ...cmd], { encoding: 'utf8', timeout: 6000 });
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, reason);
    assert.doesNotMatch(result.stdout, /\.png/);
  }
});

test('the real Linux harness returns a delayed GTK window through read_image to the model', { skip, timeout: 90000 }, async t => {
  const worker = await startScriptedWorker({ chunkDelayMs: 5 });
  const dir = mkdtempSync(join(tmpdir(), 'strata-gui-test-'));
  const ws = join(dir, 'workspace');
  mkdirSync(ws);
  const bridge = createAgentBridge({
    dataDir: dir, env: process.env,
    localInstances: () => [{ id: 'gui', label: 'Test', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots: 1, vision: true }],
    connections: () => [],
  });
  t.after(async () => { await bridge.close(); await worker.close(); rmSync(dir, {recursive:true,force:true}); });
  writeFileSync(join(ws, 'test.py'), `
import time, gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk, Gdk
assert type(Gdk.Display.get_default()).__name__ == "X11Display"
time.sleep(0.6)
w = Gtk.Window()
w.set_default_size(420,220)
w.add(Gtk.Label(label="Preview test"))
w.show_all()
Gtk.main()
`);
  const call = (tool, args) => bridge.runTurn({
    chatId: 'gui', message: 'SCRIPT:call ' + tool + ' ' + JSON.stringify(args),
    workspacePath: ws, mode: 'bypass', onFrame: () => {},
  });
  await call('bash', {command: '"' + preview + '" -- /usr/bin/python3 test.py', description:'Preview the test window'});
  const result = worker.requests.map(r => r.raw).join('\n');
  assert.match(worker.requests[0].raw.slice(0, 4000), /polystrata-preview/);
  const path = /Captured 420x220\. Inspect with read_image: (\/tmp\/polystrata-preview-[\w-]+\.png)/.exec(result)?.[1];
  assert.ok(path, 'expected a 420x220 PNG from the GTK window');
  t.after(() => unlinkSync(path));
  await call('read_image', {file_path:path});
  const png = readFileSync(path).toString('base64');
  assert.ok(worker.requests.some(r => r.raw.includes('data:image/png;base64,' + png)), 'image bytes reached the model');
});
