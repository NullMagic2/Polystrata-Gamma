import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, mkdirSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {withFlashNextLoop,flashNextLoopReady} from '../server/flash-next-loop.mjs';
import {qwen4WithLoop,qwen4LoopChoice,qwen4GgufResources} from '../server/qwen4.mjs';
import {withQwen4Dflash2} from '../server/qwen4-dflash2.mjs';
const hw={ram_gb:121,gpus:[{index:0,arch:'gfx1100',usable:true}]};
function fixture(fn){
 const root=mkdtempSync(join(tmpdir(),'poly-loop-')),old=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
 mkdirSync(join(root,'flash-next-loop'));
 for(const f of ['strata','BUILD.json','strata-flash-next','qwen4-dflash2.pack','Qwen4-35B-A3B-Loop.safetensors','loop-supported.json','flash-next-loop/ckpt_final.safetensors','flash-next-loop/ckpt_final.json','flash-next-loop/dflash2.pack','flash-next-loop/supported.json'])writeFileSync(join(root,f),'fixture');
 process.env.POLYSTRATA_QWEN4_DFLASH2_DIR=root;
 try{fn(root);}finally{if(old===undefined)delete process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;else process.env.POLYSTRATA_QWEN4_DFLASH2_DIR=old;rmSync(root,{recursive:true});}
}
const value=(cfg,flag)=>cfg.args[cfg.args.indexOf(flag)+1];
test('extra-pass choices survive serialization and preserve custom reserves and thinking independence',()=>fixture(root=>{
 const cfg={backend:'hip',arch:'qwen4exp_q4_lite',model_name:'qwen4-35b-a3b-ud-iq4_xs',drafting:'dflash2',loop_direct_t1:true,args:['--native','trunk40-UD-IQ4_XS.gguf','--vram-reserve-mib','512'],user_args:['--vram-reserve-mib','512'],env:{STRATA_RAM_KEEP_GIB:'3'}};
 for(const [choice,passes] of [['on',2],['twice',3]]){
  const saved=qwen4WithLoop(cfg,choice,join(root,'Qwen4-35B-A3B-Loop.safetensors'));
  assert.equal(qwen4LoopChoice(JSON.parse(JSON.stringify(saved))),choice);
  const launch=withQwen4Dflash2(qwen4GgufResources(saved,'work',hw),hw,root);
  assert.equal(value(launch,'--loop-passes'),String(passes));assert.equal(launch.loop_direct_t1,false);
  assert.equal(launch.env.STRATA_RAM_KEEP_GIB,'3');assert.equal(value(launch,'--vram-reserve-mib'),'512');
  assert.equal(launch.env.POLYSTRATA_HIP_WORKSPACE_MIB,String(1024*passes));
  const off=qwen4WithLoop(saved,'off',null);assert.equal(qwen4LoopChoice(off),'off');assert.ok(!off.args.includes('--loop-adapter'));assert.equal(off.qwen4_loop_passes,undefined);
 }
}));
test('Flash Next uses its own adapter, both extra-pass choices and one drafter',()=>fixture(root=>{
 const cfg={backend:'hip',model_name:'qwen3.8-flash-next-iq3_s',gpu:0,args:['--native','Flash.gguf','--mtp','/mtp','--spec','4','--vram-reserve-mib','512'],user_args:['--vram-reserve-mib','512'],env:{STRATA_RAM_KEEP_GIB:'8'}};
 assert.equal(withFlashNextLoop(cfg,hw,root),cfg);
 for(const [choice,passes] of [['on',2],['twice',3]])for(const drafting of ['dflash2','off']){
  const saved={...cfg,flash_loop:choice,drafting},before=structuredClone(saved),launch=withFlashNextLoop(saved,hw,root);
  assert.deepEqual(saved,before);assert.equal(value(launch,'--loop-passes'),String(passes));assert.equal(launch.loop_direct_t1,false);
  assert.equal(launch.exe,join(root,'strata-flash-next'));assert.equal(launch.parallel,1);assert.equal(launch.mtp,false);assert.ok(!launch.args.includes('--mtp'));
  assert.equal(value(launch,'--vram-reserve-mib'),'512');assert.equal(launch.env.STRATA_RAM_KEEP_GIB,'8');
  if(drafting==='dflash2')assert.equal(launch.draft_model,join(root,'flash-next-loop/dflash2.pack'));
 }
 for(const change of [{backend:'cuda'},{gpu:[0,1]},{parallel:2},{drafting:'mtp'}])assert.throws(()=>withFlashNextLoop({...cfg,flash_loop:'on',...change},hw,root));
 assert.equal(flashNextLoopReady({gpus:[]},root),false);
 const other={...cfg,model_name:'qwen4-35b-a3b-ud-iq4_xs',flash_loop:'on'};assert.equal(withFlashNextLoop(other,hw,root),other);
}));
test('Flash Next validates the active HIP card independently of desktop memory coordination',()=>fixture(root=>{
 const cfg={backend:'hip',model_name:'qwen3.8-flash-next-iq3_s',flash_loop:'on',drafting:'off'};
 for(const index of [0,1]){
  const gpu={index,arch:'gfx1100',usable:true,vendor:'amd',reservation_driver:'slate_xtx_7900'};
  const hardware={gpus:[{index:1-index,arch:'gfx1103',usable:false},gpu]};
  for(const selection of [{},{gpu:index},{gpu:[String(index)]}]){
   assert.equal(withFlashNextLoop({...cfg,...selection},hardware,root).gpu,index);
  }
  for(const selection of [{gpu:1-index},{gpu:[0,1]},{gpu:[]},{gpu_none:true},{gpu:index,hip_ordinal:1-index}]){
   assert.throws(()=>withFlashNextLoop({...cfg,...selection},hardware,root),/GPU selection failed/);
  }
 }
}));
