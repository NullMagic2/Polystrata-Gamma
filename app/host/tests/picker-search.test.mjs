import test from 'node:test';
import assert from 'node:assert/strict';
import { pickerMatch } from '../src/lib/picker-search.ts';

test('model and version search ignores case and separators', () => {
  assert.ok(pickerMatch('qwen 3.8 flash next')('Qwen3.8-Flash-Next'));
  assert.ok(pickerMatch('iq4 xs')('UD-IQ4_XS'));
  assert.ok(pickerMatch('IQ4_XS')('UD-IQ4 XS'));
  assert.ok(!pickerMatch('iq4 xs')('UD-IQ4_NL'));
});

test('all query words must match, in any field or order', () => {
  assert.ok(pickerMatch('baixado unsloth')('Unsloth Dynamic GGUF', undefined, 'Baixado'));
  assert.ok(!pickerMatch('baixado unsloth')('Unsloth Dynamic GGUF', undefined));
  assert.ok(pickerMatch('   ')(undefined));
});

test('search handles localized labels', () => {
  assert.ok(pickerMatch('automatico')('Automático (recomendado)'));
  assert.ok(pickerMatch('モデル')('モデルを選択'));
});
