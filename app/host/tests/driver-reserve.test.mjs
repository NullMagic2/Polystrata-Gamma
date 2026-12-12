import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const entry = fileURLToPath(new URL('../src/lib/driver-reserve.ts', import.meta.url));
const bundle = await build({entryPoints:[entry], bundle:true, write:false, format:'esm'});
const {driverManagesMemory, driverForModel} = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].text).toString('base64'));

const amd = {index:0, vendor:'amd', driver:'amdgpu', name:'RX 7900', vram_gb:24, usable:true};
const slate = {...amd, index:1, reservation_driver:'slate_xtx_7900'};
const native = {hardware:{engine_vendor:'amd', gpus:[amd,slate]}, instances:[], installed:{models:[]}};
const primary = {0:'helper',1:'main'};
const secondary = {0:'main',1:'helper'};

test('only a usable Slate primary hides the reservation controls', () => {
  assert.equal(driverManagesMemory(native.hardware, primary),true);
  assert.equal(driverManagesMemory(native.hardware, secondary),false);
  assert.equal(driverManagesMemory(native.hardware, {0:'off',1:'off'}),false);
  assert.equal(driverManagesMemory({gpus:[{...slate,usable:false}]},primary),false);
  assert.equal(driverForModel(null),false);
  assert.equal(driverForModel({...native,hardware:{gpus:[amd]}}),false);
  assert.equal(driverForModel({...native,hardware:{gpus:[slate]}}),true);
  assert.equal(driverForModel({...native,hardware:{gpus:[{...amd,integrated:true,vram_gb:2},slate]}}),true);
});

test('Settings respects chosen, running and saved roles in that order', () => {
  const saved = {...native,installed:{models:[{model:'flash',gpuRoles:primary}]}};
  assert.equal(driverForModel(saved,'flash'),true);
  const running = {...saved,instances:[{id:'active',model:'flash',status:'ready',gpus:[1,0]}],defaultId:'active'};
  assert.equal(driverForModel(running,'flash'),false);
  assert.equal(driverForModel(running,'flash',primary),true);
  assert.equal(driverForModel(running,'flash',secondary),false);
  assert.equal(driverForModel({...running,instances:[{...running.instances[0],gpus:[0,1]}]}),true);
});
