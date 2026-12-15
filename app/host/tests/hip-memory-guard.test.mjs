import test from 'node:test';
import assert from 'node:assert/strict';
import {hipMemoryGuard,hipStagedEnv,selectMainGpu,usesSlateDriver} from '../server/hip-memory-guard.mjs';
const lib=import.meta.filename;
const hardware={gpus:[{index:0,vram_gb:24,uma:false}]};
test('Linux HIP launches bound their free-memory counter without changing custom reserves',()=>{
 if(process.platform!=='linux')return;
 const cfg={backend:'hip',gpu:0,args:['--vram-reserve-mib','512'],env:{STRATA_RAM_KEEP_GIB:'32',LD_PRELOAD:'/custom/library.so'}};
 const before=structuredClone(cfg),out=hipMemoryGuard(cfg,hardware,lib);
 assert.equal(out.env.LD_PRELOAD,lib+':/custom/library.so');
 assert.equal(out.env.STRATA_RAM_KEEP_GIB,'32');assert.deepEqual(out.args,cfg.args);assert.deepEqual(cfg,before);
 assert.equal(hipMemoryGuard(out,hardware,lib).env.LD_PRELOAD,out.env.LD_PRELOAD);
});
test('no guard is injected for unsupported, shared-memory, or missing-library launches',()=>{
 const cfg={backend:'hip',gpu:0};
 assert.equal(hipMemoryGuard(cfg,hardware,'/missing/polystrata-guard.so'),cfg);
 assert.equal(hipMemoryGuard({...cfg,backend:'cuda'},hardware,lib).env,undefined);
 assert.equal(hipMemoryGuard(cfg,{gpus:[{index:0,uma:true}]},lib),cfg);
});
test('Slate and Linux 7.0+ HIP launches stage pageable transfers across all engines',()=>{
 const slateHw={gpus:[
  {index:0,vendor:'amd',vram_gb:24,usable:true,reservation_driver:'amdgpu'},
  {index:1,vendor:'amd',vram_gb:24,usable:true,reservation_driver:'slate_xtx_7900'},
 ]};
 assert.equal(selectMainGpu({backend:'hip',gpu:[0,1]},slateHw)?.index,1);
 assert.equal(usesSlateDriver({backend:'hip',gpu_roles:{0:'helper',1:'main'}},slateHw),true);
 assert.equal(usesSlateDriver({backend:'hip',gpu:[1,0]},slateHw),false);
 const staged=hipStagedEnv({backend:'hip',gpu:1,env:{STRATA_ARENA_PIN_GIB:'4'}},slateHw,{release:'6.14.0-generic',localPackage:false});
 assert.deepEqual(staged.env,{
  STRATA_ARENA_PIN_GIB:'4',
  STRATA_ARENA_LOCK:'0',
  STRATA_NO_ARENA_THP:'1',
  GPU_PINNED_MIN_XFER_SIZE:'1000000',
 });
 const kernel70=hipStagedEnv({backend:'hip',gpu:0},slateHw,{release:'7.0.0-48-generic',localPackage:true});
 assert.equal(kernel70.env.STRATA_ARENA_PIN_GIB,'none');
 assert.equal(kernel70.env.STRATA_NO_ARENA_THP,'1');
 const untouched=hipStagedEnv({backend:'hip',gpu:0},slateHw,{release:'6.14.0-generic',localPackage:false});
 assert.equal(untouched.env,undefined);
});
