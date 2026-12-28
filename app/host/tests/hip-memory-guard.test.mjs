import test from 'node:test';
import assert from 'node:assert/strict';
import {hipMemoryGuard,hipStagedEnv,hostMemoryPinPressure,selectMainGpu,usesSlateDriver} from '../server/hip-memory-guard.mjs';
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
test('hostMemoryPinPressure detects VM shmem and commit exhaustion across hardware scales without hardcoded GiB caps',()=>{
 const calm16=`MemTotal: 16384000 kB\nShmem: 512000 kB\nUnevictable: 0 kB\nCommitLimit: 12000000 kB\nCommitted_AS: 4000000 kB\nSwapTotal: 4000000 kB\nSwapFree: 3500000 kB\n`;
 assert.equal(hostMemoryPinPressure(calm16),false);
 const vm16=`MemTotal: 16384000 kB\nShmem: 4096000 kB\nUnevictable: 0 kB\nCommitLimit: 12000000 kB\nCommitted_AS: 6000000 kB\nSwapTotal: 4000000 kB\nSwapFree: 3000000 kB\n`;
 assert.equal(hostMemoryPinPressure(vm16),true);
 const commit512=`MemTotal: 536870912 kB\nShmem: 1048576 kB\nUnevictable: 0 kB\nCommitLimit: 300000000 kB\nCommitted_AS: 295000000 kB\nSwapTotal: 8388608 kB\nSwapFree: 100000 kB\n`;
 assert.equal(hostMemoryPinPressure(commit512),true);
 const hw={gpus:[{index:0,vendor:'amd',vram_gb:16,usable:true,reservation_driver:'amdgpu'}]};
 const staged=hipStagedEnv({backend:'hip',gpu:0},hw,{release:'6.8.0-generic',localPackage:false,meminfo:vm16});
 assert.equal(staged.env.STRATA_ARENA_LOCK,'0');
 assert.equal(staged.env.STRATA_ARENA_PIN_GIB,'none');
});
