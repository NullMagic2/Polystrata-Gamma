import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';

const root = resolve(import.meta.dirname, '..');
const read = (p) => readFileSync(resolve(root, p), 'utf8');
const liquid = read('src/styles/liquid.css');

test('every screen header title uses the chat title step, from one rule', () => {
  const rule = liquid.match(/\.chat-toolbar__conversation h1,\s*\.main__head \.main__title \{([^}]*)\}/);
  assert.ok(rule, 'the chat title and the screen titles share one rule');
  assert.match(rule[1], /font-size:\s*var\(--st-fs-md\)/);
  assert.match(liquid, /\.main__head \.main__title \{ font-weight: 600; \}/);
  const imports = [...read('src/main.tsx').matchAll(/import '\.\/styles\/([^']+)'/g)].map(m => m[1]);
  assert.deepEqual(imports.slice(-2), ['liquid.css', 'studio.css']);
});

test('the chat heading is available to screen readers without repeating the sidebar title visually', () => {
  const toolbar = read('src/components/ChatToolbar.tsx');
  assert.ok(toolbar.includes('<h1 className="sr-only">{title}</h1>'));
  assert.match(read('src/styles/app.css'), /[.]sr-only *\{[^}]*clip-path: inset\(50%\)/);
  assert.match(read('src/app/Sidebar.tsx'), /sessionTitle\(s\)/);
});

test('the Tasks header has no subtitle under it', () => {
  const tasks = read('src/screens/Tasks.tsx');
  assert.ok(!/Everything that is running, waiting for you/.test(tasks));
  assert.ok(!/<Screen[^\n]*\bsub=/.test(tasks));
});
