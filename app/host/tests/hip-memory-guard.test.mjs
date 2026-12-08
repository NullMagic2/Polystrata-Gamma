import test from 'node:test';
import assert from 'node:assert/strict';
import {hipMemoryGuard} from '../server/hip-memory-guard.mjs';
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
