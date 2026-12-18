import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { ActivityGroups } from '../server/agent/deliverables.mjs';
import { AGENT_PROMPT } from '../server/agent/preset.mjs';

async function loadTs(relPath) {
  const result = await build({
    entryPoints: [fileURLToPath(new URL(`../src/${relPath}`, import.meta.url))],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    loader: { '.json': 'json' },
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

globalThis.window ??= globalThis;
globalThis.localStorage ??= { getItem: () => null, setItem: () => {} };
globalThis.navigator ??= { language: 'en' };

test('AGENT_PROMPT discourages single-tool filler narration and promotes todo_write stages within length cap', () => {
  assert.ok(AGENT_PROMPT.length < 1600, `AGENT_PROMPT must stay <1600 chars, got ${AGENT_PROMPT.length}`);
  assert.match(AGENT_PROMPT, /Never narrate single tool calls/);
  assert.match(AGENT_PROMPT, /todo_write/);
});

test('ActivityGroups maps strata-visual-browser & workspace_search properly and skips todo_write noise', () => {
  const frames = [];
  const groups = new ActivityGroups({ emit: f => frames.push(f) });
  groups.card({ id: 'c1', name: 'todo_write', state: 'done' });
  assert.equal(frames.length, 0, 'todo_write does not create "Used 1 tool" clutter');

  groups.card({ id: 'c2', name: 'mcp__strata-visual-browser__open', state: 'done' });
  groups.card({ id: 'c3', name: 'mcp__strata-visual-browser__inspect_design', state: 'done' });
  groups.card({ id: 'c4', name: 'mcp__strata-memory__workspace_search', state: 'done' });
  groups.end();

  const last = frames.at(-1);
  assert.equal(last.counts.browser, 2);
  assert.equal(last.counts.search, 1);
  assert.equal(last.counts.other ?? 0, 0);
});

test('deriveStages extracts explicit todo_write stages and falls back cleanly on >=3 tool sequences', async () => {
  const S = await loadTs('components/StageChecklist.tsx');

  // Below 3 tools without todo_write: stays minimal (null)
  assert.equal(S.deriveStages([
    { id: '1', name: 'read', args: {}, preview: '', effect: '', scope: 'read', state: 'done' },
  ], true), null);

  // Explicit todo_write stages
  const fromTodos = S.deriveStages([
    {
      id: 't1',
      name: 'todo_write',
      args: {
        todos: [
          { content: 'Plan voxel renderer', status: 'completed' },
          { content: 'Build sparrow.html', status: 'in_progress' },
          { content: 'Verify in browser', status: 'pending' },
        ],
      },
      preview: '',
      effect: '',
      scope: 'read',
      state: 'done',
    },
  ], true);
  assert.equal(fromTodos.items.length, 3);
  assert.equal(fromTodos.doneCount, 1);
  assert.equal(fromTodos.activeIndex, 1);
  assert.equal(fromTodos.activeTitle, 'Build sparrow.html');

  // Auto-derived stages when model executes >= 3 non-todo tools
  const auto = S.deriveStages([
    { id: 'a1', name: 'read', args: {}, preview: '', effect: '', scope: 'read', state: 'done', durationMs: 1200 },
    { id: 'a2', name: 'write', args: {}, preview: '', effect: '', scope: 'write', state: 'done', durationMs: 8400 },
    { id: 'a3', name: 'mcp__strata-visual-browser__open', args: {}, preview: '', effect: '', scope: 'connected', state: 'running' },
  ], true);
  assert.equal(auto.items.length, 3);
  assert.equal(auto.activeIndex, 2);
  assert.match(auto.activeTitle, /Verify in browser/);
  assert.equal(S.formatStageDuration(4167_000), '1h 09m');
});

test('live-status replaces passive Waiting for the model with active stage/engine feedback and formats hours', async () => {
  const L = await loadTs('lib/live-status.ts');
  const waitingFrame = { seq: 1, phase: 'waiting', code: 'model-working', text: 'Working out the next step…', elapsedMs: 0, receivedAt: 0 };

  assert.equal(L.statusWords(waitingFrame), 'Waiting for the model…', 'legacy unit contract preserved');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { enginePhase: 'prompt' }), 'Reading context…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { stageTitle: 'Verify in browser & preview' }), 'Verify in browser & preview…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { enginePhase: 'generating' }), 'Generating next step…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { stalledSec: 52 }), 'No activity for 52s');
  assert.equal(L.formatTurnElapsed(0, 4167_000), '1h 09m');
  assert.equal(L.formatTurnElapsed(0, 64_000), '1m 04s');
});

test('live reading reports native prompt progress and distinguishes a later queued chat', async () => {
  const L = await loadTs('lib/live-status.ts');
  const live = { state: 'reading', prompt_read: 77371, prompt_total: 91730, elapsed_s: 449, queued: 1 };
  assert.deepEqual(L.promptProgress(live, 452), { done: 77371, total: 91730, pct: 84, queued: false });
  assert.deepEqual(L.promptProgress(live, 40), { queued: true });
  // An older in-flight request (e.g. another chat or /compact) must not bleed into a newly opened chat even while queued === 0
  assert.deepEqual(L.promptProgress({ ...live, queued: 0 }, 2), { queued: true });
  assert.equal(L.promptProgress({ ...live, state: 'generating' }, 452), null);
  assert.deepEqual(L.promptProgress({ ...live, state: 'generating' }, 20), { queued: true });
  assert.equal(L.promptProgress({ state: 'reading', prompt_total: 0 }, 50), null);
  assert.equal(L.promptProgress({ state: 'reading', prompt_read: 99, prompt_tokens: 100 }, 30).pct, 99);
  assert.equal(L.activeStatusWords({ phase: 'waiting', code: 'model-working' }, 0, { enginePhase: 'reading' }), 'Reading context…');
  assert.equal(L.activeStatusWords({ phase: 'waiting', code: 'reading-prompt' }, 0, { enginePhase: 'reading', completedStages: 2 }), 'Reading context…');
});

test('reading reports only uncached work and does not assume a new send is reading', async () => {
  const L = await loadTs('lib/live-status.ts');
  const live = { state: 'reading', prompt_total: 204644, prompt_read: 204435, reused: 204226 };
  assert.deepEqual(L.promptProgress(live, 3), { done: 209, total: 418, pct: 50, queued: false });
  assert.equal(L.promptProgress({ ...live, reused: live.prompt_total }, 3), null);
  const waiting = { phase: 'waiting', code: 'reading-prompt' };
  assert.equal(L.activeStatusWords(waiting, 0, { enginePhase: 'idle' }), 'Waiting for the model…');
  assert.equal(L.activeStatusWords(waiting, 0, { enginePhase: 'reading' }), 'Reading your message…');
});

test('local text retains a stable prefix beyond 40 messages without bringing back old pictures', async () => {
  const { localHistoryWindow } = await loadTs('lib/local-history.ts');
  const rows = Array.from({ length: 96 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: String(i) }));
  rows[1].content = 'a'.repeat(130000) + 'END';
  let previous = [];
  for (let i = 2; i <= rows.length; i += 2) {
    const current = localHistoryWindow(rows.slice(0, i));
    assert.deepEqual(current, rows.slice(0, i));
    assert.deepEqual(current.slice(0, previous.length), previous);
    previous = current;
  }
  rows[0].photos = ['old'];
  rows[94].photos = ['new'];
  const current = localHistoryWindow(rows);
  assert.equal(current[0].photos, undefined);
  assert.deepEqual(rows[0].photos, ['old']);
  assert.deepEqual(current[94].photos, ['new']);
  assert.equal(current[1].content, rows[1].content);
});
