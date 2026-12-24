// #6048: after 0.2.14 the DeepSeek models of an earlier PolyStrata (strata_control/retired.py) disappeared from Settings -> Storage, so their
// files (138 GB and 155 GB for the reporter) could no longer be seen or freed there; the Models page only says "no longer supported".
// Storage lists them again, with Control's own line (no new text), their size when it is known, and the usual Delete, which opens the same
// confirmation as any model (nothing is deleted without it). The files are never touched otherwise.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const storage = readFileSync(fileURLToPath(new URL('../src/components/SettingsStorage.tsx', import.meta.url)), 'utf8').replace(/\r\n/g, '\n');

test('Settings -> Storage focuses on the models folder without duplicating the downloaded models list', () => {
  assert.doesNotMatch(storage, /Downloaded models/);
  assert.match(storage, /ModelsFolderCard/);
});
