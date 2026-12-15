import test from 'node:test';
import assert from 'node:assert/strict';
import { applyInferencePower } from '../server/inference-power.mjs';

test('power profiles only shorten child waits and leave explicit overrides alone', () => {
  const base = { args: ['--ple-direct', '--threads', '12'], env: { STRATA_POOL_SPIN_US: '99' } };
  const inherited = { OMP_WAIT_POLICY: 'ACTIVE' };
  const quiet = { ...base };
  applyInferencePower(quiet, 'quiet', inherited);
  const balanced = { ...base };
  applyInferencePower(balanced, 'balanced', inherited);
  assert.equal(quiet.env.STRATA_POOL_SPIN_US, '99');
  assert.equal(quiet.env.OMP_WAIT_POLICY, undefined);
  assert.equal(inherited.OMP_WAIT_POLICY, 'ACTIVE');
  assert.ok(Number(quiet.env.STRATA_POLY_CPU_SPIN_US) > 0);
  assert.ok(Number(quiet.env.STRATA_POLY_CPU_SPIN_US) < Number(balanced.env.STRATA_POLY_CPU_SPIN_US));
  assert.deepEqual(base.env, { STRATA_POOL_SPIN_US: '99' });
  assert.deepEqual(quiet.args, ['--ple-direct', '--threads', '12']);
  for (const mode of ['maximum', 'invalid']) {
    const config = { ...base };
    applyInferencePower(config, mode, {});
    assert.deepEqual(config, base);
  }
});

test('Inference power opens directly from Settings below Context and memory', async () => {
  const { readFile } = await import('node:fs/promises');
  const view = await readFile(new URL('../src/screens/Settings.tsx', import.meta.url), 'utf8');
  assert.match(view, /name: 'Context and memory'[^}]*},\s*\{ name: 'Inference power', icon: 'bolt', sections: \['Inference power'\]/);
  assert.match(view, /section: 'Inference power'[^\n]+<InferencePowerSetting \/>/);
  assert.doesNotMatch(view, /section: 'General'[^\n]+<InferencePowerSetting \/>/);
});
