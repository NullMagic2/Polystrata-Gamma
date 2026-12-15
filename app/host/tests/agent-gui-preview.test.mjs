import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { createServer } from 'node:http';
import { createLlmProxy } from '../server/agent/llm-shape.mjs';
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
  // Exercise the native request shaper as well as the Harness adapter.
  const proxy = createLlmProxy({ targetOf: key => bridge.llmTarget(key), samplingNow: () => null });
  const front = createServer((req, res) => {
    const [, key, rest] = req.url.match(/^\/api\/internal\/agent-llm\/([^/]+)(\/.*)$/);
    proxy(req, res, key, rest);
  });
  await new Promise(resolve => front.listen(0, '127.0.0.1', resolve));
  const bridge = createAgentBridge({
    proxyBase: `http://127.0.0.1:${front.address().port}/api/internal/agent-llm`,
    dataDir: dir, env: process.env,
    localInstances: () => [{ id: 'gui', label: 'Test', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots: 1, vision: true }],
    connections: () => [],
  });
  t.after(async () => { await bridge.close(); front.close(); await worker.close(); rmSync(dir, {recursive:true,force:true}); });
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
  const dataUrl = 'data:image/png;base64,' + png;
  const first = worker.requests.find(r => r.raw.includes(dataUrl));
  assert.ok(first, 'image bytes reached the model');
  // A later tool result must extend the prompt without modifying the first
  // screenshot, even across a real user turn and the adapter's image wrapper.
  const before = JSON.parse(first.raw);
  const secondPath = join(ws, 'another.png');
  writeFileSync(secondPath, readFileSync(path));
  await call('read_image', {file_path:secondPath});
  const after = JSON.parse(worker.requests.at(-1).raw);
  assert.equal(JSON.stringify(after.messages).split(dataUrl).length - 1, 2);
  assert.deepEqual(after.tools, before.tools);
  assert.equal(JSON.stringify(after.messages.slice(0, before.messages.length)) === JSON.stringify(before.messages), true,
    'previous prompt including screenshot should be an exact prefix');
});

test('private HiDPI capture uses physical pixels and crops the same window through both paths', {skip, timeout: 30000}, t => {
  const code = `
import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk
w = Gtk.Window()
w.set_default_size(340, 180)
w.move(20, 30)
w.add(Gtk.Label(label="Private preview test"))
w.show_all()
assert w.get_scale_factor() == 2
Gtk.main()
`;
  const methods = ['gdk'];
  if (['ffmpeg','import','scrot'].some(name => existsSync('/usr/bin/' + name))) methods.push('cli');
  for (const how of methods) {
    const result = spawnSync(preview, ['--capture', how, '--wait', '0.25', '--timeout', '6', '--', '/usr/bin/python3', '-c', code],
      { encoding: 'utf8', timeout: 12000, env: {...process.env, POLYSTRATA_PREVIEW_BACKEND:'xvfb', GDK_SCALE:'2'} });
    assert.equal(result.status, 0, how + ': ' + result.stderr);
    const path = result.stdout.match(/read_image: (\/tmp\/polystrata-preview-[\w-]+\.png)/)?.[1];
    assert.ok(path);
    t.after(() => unlinkSync(path));
    const png = readFileSync(path);
    assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [680, 360], how);
  }
});
