import test from 'node:test';
import assert from 'node:assert/strict';
import { findInteractionRange, removeInteraction } from '../src/lib/chat-interactions.ts';

const sample = [
  { id: 'u1', role: 'user' },
  { id: 'a1', role: 'assistant' },
  { id: 'u2', role: 'user' },
  { id: 'a2', role: 'assistant' },
  { id: 'a2b', role: 'assistant' },
  { id: 'u3', role: 'user' },
  { id: 'a3', role: 'assistant' },
];

test('removes first, middle, or last user-AI interaction cleanly from either bubble', () => {
  const fromUser = removeInteraction(sample, 'u2');
  const fromAssistant = removeInteraction(sample, 'a2');
  const fromContinuation = removeInteraction(sample, 'a2b');

  assert.deepEqual(fromUser.range, [2, 4]);
  assert.deepEqual(fromAssistant.range, [2, 4]);
  assert.deepEqual(fromContinuation.range, [2, 4]);
  assert.deepEqual(fromUser.messages.map(m => m.id), ['u1', 'a1', 'u3', 'a3']);
  assert.deepEqual(fromAssistant.messages.map(m => m.id), ['u1', 'a1', 'u3', 'a3']);

  const dropFirst = removeInteraction(sample, 'u1');
  assert.deepEqual(dropFirst.messages.map(m => m.id), ['u2', 'a2', 'a2b', 'u3', 'a3']);

  const dropLast = removeInteraction(sample, 'a3');
  assert.deepEqual(dropLast.messages.map(m => m.id), ['u1', 'a1', 'u2', 'a2', 'a2b']);
});

test('handles unanswered user turns, orphan leading assistant messages, and unknown IDs', () => {
  const edge = [
    { id: 'a0', role: 'assistant' },
    { id: 'u1', role: 'user' },
    { id: 'u2', role: 'user' },
    { id: 'a2', role: 'assistant' },
  ];
  assert.deepEqual(findInteractionRange(edge, 'a0'), [0, 0]);
  assert.deepEqual(findInteractionRange(edge, 'u1'), [1, 1]);
  assert.deepEqual(findInteractionRange(edge, 'u2'), [2, 3]);
  assert.equal(removeInteraction(edge, 'missing'), null);
});
