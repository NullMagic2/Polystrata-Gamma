import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  DEFAULT_LORA_SCALE,
  autoFlashNextLora,
  flashNextDefault,
  formatLoraName,
  peekGgufLora,
  scanLoraFolder,
  normalizeLoraScale,
  withLoraConfig,
  loraConfigOf,
  applyLoraLaunch,
} from '../server/lora-adapters.mjs';
import { validateNativeSettings } from '../server/native-settings.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';

function makeMinimalGgufLora(path, alpha = 32.0, tensors = 250) {
  const k1 = Buffer.from('general.type', 'utf8');
  const v1 = Buffer.from('adapter', 'utf8');
  const k2 = Buffer.from('adapter.type', 'utf8');
  const v2 = Buffer.from('lora', 'utf8');
  const k3 = Buffer.from('adapter.lora.alpha', 'utf8');
  const chunks = [];
  const hdr = Buffer.alloc(24);
  hdr.writeUInt32LE(0x46554747, 0);
  hdr.writeUInt32LE(3, 4);
  hdr.writeBigUInt64LE(BigInt(tensors), 8);
  hdr.writeBigUInt64LE(3n, 16);
  chunks.push(hdr);
  const strKv = (k, v) => {
    const b = Buffer.alloc(8 + k.length + 4 + 8 + v.length);
    let o = 0;
    b.writeBigUInt64LE(BigInt(k.length), o); o += 8;
    k.copy(b, o); o += k.length;
    b.writeUInt32LE(8, o); o += 4;
    b.writeBigUInt64LE(BigInt(v.length), o); o += 8;
    v.copy(b, o);
    return b;
  };
  chunks.push(strKv(k1, v1), strKv(k2, v2));
  const f32 = Buffer.alloc(8 + k3.length + 4 + 4);
  let o = 0;
  f32.writeBigUInt64LE(BigInt(k3.length), o); o += 8;
  k3.copy(f32, o); o += k3.length;
  f32.writeUInt32LE(6, o); o += 4;
  f32.writeFloatLE(alpha, o);
  chunks.push(f32);
  writeFileSync(path, Buffer.concat(chunks));
}

test('formatLoraName formats Umbra-Adapter.gguf cleanly', () => {
  assert.equal(formatLoraName('Umbra-Adapter.gguf'), 'Umbra Adapter');
  assert.equal(formatLoraName('/tmp/my_custom-lora.gguf'), 'my custom lora');
});

test('scanLoraFolder discovers valid GGUF LoRA adapters and skips non-GGUF files', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-lora-test-'));
  try {
    const umbra = join(dir, 'Umbra-Adapter.gguf');
    makeMinimalGgufLora(umbra, 32, 250);
    writeFileSync(join(dir, 'not-gguf.gguf'), 'hello world');
    writeFileSync(join(dir, 'notes.txt'), 'ignore me');
    const res = scanLoraFolder(dir);
    assert.equal(res.exists, true);
    assert.equal(res.adapters.length, 1);
    assert.equal(res.adapters[0].name, 'Umbra Adapter');
    assert.equal(res.adapters[0].alpha, 32);
    assert.equal(res.adapters[0].tensors, 250);
    assert.equal(res.adapters[0].path, umbra);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('withLoraConfig persists flags cleanly and strips them when turned off or scale is 0', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-lora-cfg-'));
  try {
    const umbra = join(dir, 'Umbra-Adapter.gguf');
    makeMinimalGgufLora(umbra, 32, 250);
    const base = {
      model_name: 'qwen4-35b-a3b-ud-iq4_xs',
      arch: 'qwen4exp_q4_lite',
      backend: 'hip',
      exe: 'component:strata-q4-lite',
      args: ['--native', '/models/trunk40-UD-IQ4_XS.gguf', '--kv', 'int8'],
    };
    const on = withLoraConfig(base, umbra, 0.85);
    assert.equal(on.lora_adapter, umbra);
    assert.equal(on.lora_scale, 0.85);
    assert.ok(on.args.includes('--lora'));
    assert.equal(on.args[on.args.indexOf('--lora') + 1], umbra);
    assert.equal(on.args[on.args.indexOf('--lora-scale') + 1], '0.85');
    assert.deepEqual(loraConfigOf(on), { adapter: umbra, scale: 0.85 });

    const zero = withLoraConfig(on, umbra, 0);
    assert.equal(zero.lora_scale, 0);
    assert.equal(zero.args.includes('--lora'), false);
    assert.equal(zero.args.includes('--lora-scale'), false);

    const off = withLoraConfig(on, 'off', 0.85);
    assert.equal(off.lora_adapter, undefined);
    assert.equal(off.args.includes('--lora'), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('applyLoraLaunch routes Qwen4 GGUF HIP to bundled strata binary even with drafting off', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-lora-launch-'));
  try {
    const umbra = join(dir, 'Umbra-Adapter.gguf');
    makeMinimalGgufLora(umbra, 32, 250);
    const fakeStrata = join(dir, 'strata');
    writeFileSync(fakeStrata, '#!/bin/sh\n');
    const cfg = withLoraConfig({
      model_name: 'qwen4-35b-a3b-ud-iq4_xs',
      arch: 'qwen4exp_q4_lite',
      backend: 'hip',
      drafting: 'off',
      exe: 'component:strata-q4-lite',
      args: ['--native', '/models/trunk40-UD-IQ4_XS.gguf'],
    }, umbra, 0.9);
    const hw = { gpus: [{ index: 0, arch: 'gfx1100', name: 'RX 7900 XTX', usable: true }] };
    const launched = applyLoraLaunch(cfg, hw, dir);
    assert.equal(launched.exe, fakeStrata);
    assert.equal(launched.args[launched.args.indexOf('--lora') + 1], umbra);
    assert.equal(launched.args[launched.args.indexOf('--lora-scale') + 1], '0.9');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Flash Next defaults to the local Abliteration adapter and remembers Off', async t => {
  const f = nativeFixture();
  const key = 'POLYSTRATA_QWEN4_DFLASH2_DIR';
  const old = process.env[key];
  process.env[key] = f.repo;
  t.after(() => {
    if (old == null) delete process.env[key];
    else process.env[key] = old;
    return f.cleanup();
  });
  const file = join(f.repo, 'qwen3.8-flash-next-abliterated-lora.gguf');
  const runFile = join(f.repo, 'strata-iq3_s.json');
  const config = {...JSON.parse(readFileSync(runFile)), model_name: 'qwen3.8-flash-next-iq3_s', backend: 'hip'};
  writeFileSync(runFile, JSON.stringify(config));
  writeFileSync(join(f.repo, 'strata-flash-next'), '');
  f.setHardware({ram_gb: 121, engine_vendor: 'amd', gpus: [{index: 0, arch: 'gfx1100', vendor: 'amd', vram_gb: 24}]});
  f.control.saveLoraFolder(f.repo);
  await f.control.refresh(true);
  const settings = () => f.control.settings('iq3_s').values;
  assert.equal(settings().lora_adapter, null);
  makeMinimalGgufLora(file, 2, 202);
  const state = f.control.state();
  assert.equal(state.lora.adapters[0].name, 'Abliteration adapter');
  assert.equal(state.lora.flashNextDefault, file);
  assert.equal(flashNextDefault(state.lora.adapters, {gpus: [{arch: 'gfx1103'}]}), null);
  assert.equal(settings().lora_adapter, file);
  assert.equal(f.control.settings('iq2_xs').values.lora_adapter, null);
  const load = async values => {
    const job = await finishJob(f.control, f.control.operation('load', {model: 'iq3_s', values}).id);
    assert.equal(job.state, 'done', job.error);
    return JSON.parse(readFileSync(f.control.resolveInstance(job.result.instanceId).configPath));
  };
  const on = await load({});
  assert.equal(on.exe, join(f.repo, 'strata-flash-next'));
  assert.ok(on.args.includes('--lora'));
  assert.equal(on.args[on.args.indexOf('--lora') + 1], file);
  assert.equal(JSON.parse(readFileSync(runFile)).lora_adapter, undefined);
  const off = await load({lora_adapter: null, lora_scale: 0.85});
  assert.ok(!off.args.includes('--lora'));
  assert.equal(settings().lora_adapter, null);
  assert.ok(!(await load({})).args.includes('--lora'));
});

test('custom Flash Next selects the routed HIP loader and can turn the adapter off again', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-lora-flash-'));
  try {
    const file = join(dir, 'qwen3.8-flash-next-abliterated-lora.gguf');
    makeMinimalGgufLora(file, 2, 202);
    const exe = join(dir, 'strata-flash-next');
    writeFileSync(exe, '');
    const hw = {gpus: [{index: 0, arch: 'gfx1100'}]};
    for (const prefix of ['swift-', 'coder-', '']) {
      const model_name = prefix + 'qwen3.8-flash-next-custom-thinkingcap-rco';
      const base = {model_name, backend: 'hip', exe: 'component:strata-engine', args: ['--ctx', '32768']};
      assert.ok(autoFlashNextLora(base, hw));
      assert.ok(!autoFlashNextLora({...base, model_name: 'qwen4-35b-a3b'}, hw));
      assert.ok(!autoFlashNextLora({...base, args: ['--lora', 'other.gguf']}, hw));
      const cfg = withLoraConfig(base, file, 0.85);
      const on = applyLoraLaunch(cfg, hw, dir);
      assert.equal(on.exe, exe);
      assert.equal(on.args[on.args.indexOf('--lora') + 1], file);
      assert.equal(on.args[on.args.indexOf('--lora-scale') + 1], '0.85');
      for (const off of [withLoraConfig(cfg, 'off', 0.85), withLoraConfig(cfg, file, 0)]) {
        const launch = applyLoraLaunch(off, hw, dir);
        assert.equal(launch.exe, base.exe);
        assert.deepEqual(launch.args, base.args);
      }
    }
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
});

test('validateNativeSettings and checkRunConfig accept decimal lora_scale and long lora_adapter paths', () => {
  assert.equal(normalizeLoraScale(undefined), DEFAULT_LORA_SCALE);
  assert.throws(() => normalizeLoraScale(2.5));
  const validated = validateNativeSettings({
    lora_adapter: '/home/x/Documentos/Strata/lora-adapters/Umbra-Adapter.gguf',
    lora_scale: 0.85,
  });
  assert.equal(validated.lora_scale, 0.85);
  const check = checkRunConfig(JSON.stringify({
    model_name: 'qwen4-35b-a3b-ud-iq4_xs',
    lora_adapter: '/home/x/Documentos/Strata/lora-adapters/Umbra-Adapter.gguf',
    lora_scale: 0.85,
    args: ['--lora', '/home/x/Documentos/Strata/lora-adapters/Umbra-Adapter.gguf', '--lora-scale', '0.85'],
  }));
  assert.equal(check.ok, true, JSON.stringify(check.issues));
  assert.equal(check.issues.length, 0, JSON.stringify(check.issues));
});

test('staged Umbra-Adapter.gguf in user folder parses cleanly when present', () => {
  const staged = '/home/x/Documentos/Strata/lora-adapters/Umbra-Adapter.gguf';
  if (!existsSync(staged)) return;
  const meta = peekGgufLora(staged);
  assert.equal(meta.valid, true);
  assert.equal(meta.alpha, 32);
  assert.equal(meta.tensors, 250);
});
