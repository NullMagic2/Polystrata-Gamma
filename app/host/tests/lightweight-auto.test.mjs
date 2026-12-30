import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { useLightTools, projectTools, loader, clock } from '../server/agent/tool-loading.mjs';
import { agentPromptFor, PREVIEW_PROMPT } from '../server/agent/preset.mjs';
import { manualDecision } from '../server/agent/plugins/strata-gate.mjs';
import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { saveGlobalSampling, readGlobalSampling, readSamplingControls, samplingDefaults } from '../server/global-sampling.mjs';

function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), 'gamma-light-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}
const open = 'mcp__strata-visual-browser__browser_open';
const click = 'mcp__strata-visual-browser__browser_click';
const tools = [loader, ...['read', 'write', 'web_search', 'mcp__browser__browser_type',
  open, click, 'mcp__custom__export', 'subagent'].map(name => ({ name }))];
const starters = [open, 'load_tools'];
const initial = { role: 'user', source: { kind: 'user', rpcId: 'req-light-1' }, content: [{ type: 'text', text: 'Tell a story' }] };
const system = { role: 'system', source: { kind: 'system-prompt' }, content: [{ type: 'text', text: agentPromptFor('linux') + PREVIEW_PROMPT + '\n\nPersonal rule' }] };
const call = { role: 'assistant', content: [{ type: 'tool-call', name: 'load_tools', arguments: '{"group":"visual_browser"}', id: 'id1' }] };
const result = { role: 'tool', toolCallId: 'id1', content: [{ type: 'text', text: 'Done' }] };
const opts = { tools, provider: 'strata-local~s0', messages: [system, initial] };
const names = messages => projectTools({ ...opts, messages }).tools.map(t => t.name);

test('Auto keeps inline pictures lightweight and tools available', () => {
  const image = { type: 'image', url: 'data:image/png;base64,AAAA' };
  const body = { mode: 'bypass', images: [image] };
  const light = useLightTools(body, [], true, 'Describe this chart');
  assert.equal(light, true);
  assert.equal(useLightTools({ ...body, useTools: true }, [], true, ''), false);
  assert.equal(useLightTools(body, ['notes.txt'], true, ''), false);
  assert.equal(useLightTools(body, [], false, ''), false);
  assert.equal(useLightTools(body, [], true, 'Check @notes'), false);
  const user = { ...initial, content: [image, ...initial.content] };
  const projected = projectTools({ ...opts, messages: [system, user] });
  assert.equal(projected.messages[1].content[0], image);
  assert.deepEqual(names([system, user]), starters);
  assert.ok(names([system, user, call, result]).includes(click));
});

test('Auto loads schemas on successful requests only and preserves instructions', () => {
  const projected = projectTools(opts);
  assert.deepEqual(names(opts.messages), starters);
  assert.match(projected.messages[0].content[0].text, /Personal rule/);
  assert.doesNotMatch(projected.messages[0].content[0].text, /todo_write|polystrata-preview/);
  const loaded = projectTools({ ...opts, messages: [...opts.messages, call, result] });
  assert.match(loaded.messages[0].content[0].text, /polystrata-preview/);
  assert.match(system.content[0].text, /todo_write/);
  assert.equal(projected.messages[1], initial);
  assert.deepEqual(names([initial, call, { ...result, isError: true }]), starters);
  assert.deepEqual(names([initial, call, { ...result, toolCallId: 'other' }]), starters);
  assert.deepEqual(names([initial, call, result]), ['read', 'write', open, click, 'load_tools']);
  // Once a turn loads a tool group or runs in tools mode, follow-up turns keep the same
  // tool schema and system prompt so token 0 stays byte-identical for KV/SSM prefix reuse.
  assert.deepEqual(names([initial, call, result, initial]), ['read', 'write', open, click, 'load_tools']);
  assert.deepEqual(names([initial, initial]), starters);
  const manual = { ...initial, source: { kind: 'user', rpcId: 'req-tools-2' } };
  assert.deepEqual(names([manual]), ['read', 'write', ...starters]);
  assert.deepEqual(names([manual, initial]), ['read', 'write', ...starters]);
  // RAM-RAG rollover archives earlier tool turns into a checkpoint; keep workspace tools loaded so
  // previously used tools like `read` do not vanish and leak raw tool calls on follow-up turns.
  const checkpoint = { role: 'user', source: { kind: 'ram-rag-checkpoint' }, content: [{ type: 'text', text: '[RAM-RAG checkpoint]' }] };
  assert.deepEqual(names([checkpoint, initial]), ['read', 'write', ...starters]);
  const usedWeb = { role: 'assistant', content: [{ type: 'tool-call', name: 'web_search', arguments: '{"queries":["q"]}', id: 'w1' }] };
  assert.ok(names([initial, usedWeb, initial]).includes('web_search'));
  assert.equal(manualDecision({ name: 'load_tools' }), null);
  assert.equal(manualDecision({ name: 'write', arguments: { file_path: 'test' } }).kind, 'ask');
  for (const context of [{ provider: 'api-external' }, { purpose: 'compaction' }, { messages: [system] }]) {
    assert.deepEqual(projectTools({ ...opts, ...context }).tools, tools.slice(1));
  }
});

test('Auto offers a browser entry point, expands it on use and leaves unavailable tools out', () => {
  const browse = { ...call, content: [{ type: 'tool-call', name: open, arguments: '{}', id: 'open' }] };
  assert.ok(names([initial, browse]).includes(click));
  assert.equal(manualDecision({ name: open, arguments: { url: 'https://example.com' } }).kind, 'ask');
  assert.equal(manualDecision({ name: clock.name }), null);
  assert.equal(manualDecision({ name: 'bash', arguments: { command: 'python3 words.py' } }).kind, 'ask');
  const alternative = 'mcp__browser__browser_navigate';
  const fallback = projectTools({ ...opts, tools: [loader, clock, { name: alternative }, { name: 'bash', deferLoading: true }] });
  assert.deepEqual(fallback.tools.map(t => t.name), [alternative, clock.name, 'load_tools']);
  const none = projectTools({ ...opts, tools: [loader, clock] });
  assert.deepEqual(none.tools.map(t => t.name), [clock.name]);
});

test('unrelated notes stay out of English and Portuguese story prompts without deleting them', t => {
  const dir = fixture(t);
  const db = createCognitiveMemoryStore({ dataDir: dir });
  t.after(() => db.close());
  const workspacePath = dir;
  const remember = entry => db.remember({ workspacePath, scope: 'workspace', ...entry });
  remember({ title: 'Storage architecture', kind: 'architecture', content: 'Use a SQLite cache for this project.' });
  remember({ title: 'Prefix error', kind: 'bugfix', content: 'Fixed a test failure on line 300 in the program.' });
  remember({ title: 'Coding rules', kind: 'convention', content: 'Always compile the project with warnings enabled.' });
  remember({ title: 'Reply language', kind: 'preference', scope: 'global', content: 'Please reply in Portuguese.' });
  const recall = message => db.recallForFirstTurn({ workspacePath, message }).block;
  for (const query of ['Tell me a nice 300-line story in prose format.', 'Conte uma história de 300 linhas em prosa.']) {
    const block = recall(query);
    assert.match(block, /Reply language/);
    assert.doesNotMatch(block, /Storage architecture|Prefix error|Coding rules/);
  }
  assert.match(recall('Explain the storage architecture'), /Storage architecture/);
  assert.match(recall('Fix the tests in the project'), /Coding rules/);
  assert.equal(db.list({ workspacePath }).length, 4);
});

test('model temperature is automatic by default and legacy custom settings stay explicit', t => {
  const file = join(fixture(t), 'sampling.json');
  assert.equal(readSamplingControls(file).model_temperature, true);
  assert.deepEqual(readGlobalSampling(file), {});
  const { model_temperature, ...legacy } = samplingDefaults;
  saveGlobalSampling({ ...legacy, temperature: 0 }, file);
  assert.equal(readGlobalSampling(file).temperature, 0);
  saveGlobalSampling({ ...samplingDefaults, temperature: 0.7, dry_multiplier: 0.2 }, file);
  assert.equal(readGlobalSampling(file).temperature, undefined);
  assert.equal(readSamplingControls(file).temperature, 0.7);
  assert.equal(readGlobalSampling(file).dry_multiplier, 0.2);
});
