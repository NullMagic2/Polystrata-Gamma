import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,symlinkSync} from 'node:fs';
import {join} from 'node:path';
import {nativeFixture,finishJob} from './helpers/native-fixture.mjs';
import {displayOnlyRadeons} from '../server/display-gpus.mjs';

test('Loop uses current roles before checking a stale saved ordinal',async t=>{
 const f=nativeFixture(), dir=f.repo;
 const file=join(dir,'strata-iq3_s.json');
 const cfg={...JSON.parse(readFileSync(file)),model_name:'qwen3.8-flash-next-iq3_s',backend:'hip',gpu:0,flash_loop:'off'};
 writeFileSync(file,JSON.stringify(cfg));
 for(const file of ['strata-flash-next','loop-supported.json'])writeFileSync(join(dir,file),'fixture');
 const key='POLYSTRATA_QWEN4_DFLASH2_DIR', old=process.env[key];
 process.env[key]=dir;
 t.after(()=>{if(old==null)delete process.env[key];else process.env[key]=old;return f.cleanup();});
 f.setHardware({ram_gb:121,engine_vendor:'amd',gpus:[
  {index:0,arch:'gfx1103',name:'AMD integrated',vram_gb:2,vendor:'amd',usable:false},
  {index:1,arch:'gfx1100',name:'AMD Radeon RX 7900',vram_gb:24,vendor:'amd',usable:true,reservation_driver:'slate_xtx_7900'}
 ]});
 await f.control.refresh(true);
 const load=async gpuRoles=>finishJob(f.control,f.control.operation('load',{model:'iq3_s',gpuRoles,values:{flash_loop:'on',drafting:'off'}}).id);
 const invalid=await load({0:'main',1:'off'});
 assert.match(invalid.error,/GPU selection failed/);
 assert.equal(JSON.parse(readFileSync(file)).flash_loop,'off');
 const valid=await load({0:'off',1:'main'});
 assert.equal(valid.state,'done',valid.error);
 const run=JSON.parse(readFileSync(f.control.resolveInstance(valid.result.instanceId).configPath));
 assert.equal(run.gpu,1);
 assert.equal(run.polystrata_flash_loop_engine,true);
 assert.equal(JSON.parse(readFileSync(file)).flash_loop,'on');
});

test('DRM-only Radeon remains separate from the KFD compute inventory',t=>{
 const f=nativeFixture(), root=f.repo;
 t.after(()=>f.cleanup());
 const node=join(root,'class/kfd/kfd/topology/nodes/1');
 mkdirSync(node,{recursive:true});
 writeFileSync(join(node,'properties'),'drm_render_minor 129\ngfx_target_version 110000\n');
 for(const n of [128,129]){
  const dev=join(root,'class/drm/renderD'+n,'device');
  mkdirSync(join(dev,'amdgpu'),{recursive:true});
  symlinkSync('amdgpu',join(dev,'driver'));
  writeFileSync(join(dev,'vendor'),'0x1002');
  writeFileSync(join(dev,'device'),n===128?'0x15bf':'0x744c');
 }
 const result=displayOnlyRadeons(root);
 assert.deepEqual(result.map(c=>c.render),['renderD128']);
 assert.match(result[0].name,/gfx1103/);
});
