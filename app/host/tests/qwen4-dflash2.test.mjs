import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,mkdirSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {withQwen4Dflash2,qwen4Dflash2Ready} from '../server/qwen4.mjs';
const hw={gpus:[{index:0,name:'RX 7900 XTX (gfx1100)',usable:true}]};
const cfg={arch:'qwen4exp_q4_lite',backend:'hip',model_name:'qwen4-35b-a3b-ud-iq4_xs',drafting:'dflash2',args:['--native','trunk40-UD-IQ4_XS.gguf','--spec','2','--vram-reserve-mib','6144'],user_args:['--vram-reserve-mib','6144'],qwen4_mtp:'/mtp',env:{STRATA_RAM_KEEP_GIB:'32',LD_PRELOAD:'/guard'}};
test('Qwen4 DFlash2 is opt-in, selects bundled files and preserves memory limits',()=>{
 const root=mkdtempSync(join(tmpdir(),'q4df-'));
 try{for(const f of ['strata','BUILD.json','qwen4-dflash2.pack'])writeFileSync(join(root,f),'fixture');
  const orig=structuredClone(cfg),got=withQwen4Dflash2(cfg,hw,root);
  assert.deepEqual(cfg,orig);assert.equal(got.exe,join(root,'strata'));assert.equal(got.mtp,false);assert.equal(got.qwen4_mtp,undefined);
  assert.equal(got.env.STRATA_RAM_KEEP_GIB,'32');assert.equal(got.env.LD_PRELOAD,'/guard');
  assert.equal(got.args[got.args.indexOf('--vram-reserve-mib')+1],'6144');assert.equal(got.args[got.args.indexOf('--spec')+1],'8');
  assert.equal(got.args[got.args.indexOf('--draft-tap')+1],'block-input');
  for(const mode of ['auto','mtp']){const x={...cfg,drafting:mode};assert.equal(withQwen4Dflash2(x,hw,root),x);}
  const off=withQwen4Dflash2({...cfg,drafting:'off'},hw,root);assert.equal(off.mtp,false);assert.equal(off.qwen4_mtp,undefined);
  const custom=withQwen4Dflash2({...cfg,user_args:[...cfg.user_args,'--spec','4','--draft-conf','0.3'],env:{...cfg.env,STRATA_DF2_PRIO:'0'}},hw,root);
  assert.equal(custom.args[custom.args.indexOf('--spec')+1],'4');assert.equal(custom.args[custom.args.indexOf('--draft-conf')+1],'0.3');assert.equal(custom.env.STRATA_DF2_PRIO,'0');
  for(const changed of [{backend:'cuda'},{parallel:2},{gpu:[0,1]},{qwen4_loop:'/loop'},{model_name:'qwen4-35b-a3b-compact',args:['--model','Qwen4-35B-A3B-Compact.strata']}])assert.throws(()=>withQwen4Dflash2({...cfg,...changed},hw,root));
 }finally{rmSync(root,{recursive:true});}
});
test('missing package or unsupported GPU does not advertise DFlash2',()=>{assert.equal(qwen4Dflash2Ready(hw,'/missing'),false);assert.throws(()=>withQwen4Dflash2(cfg,{gpus:[]},'/missing'));});
test('validated Loop package preserves DFlash2 window, custom budgets and explicit Off',()=>{
 const root=mkdtempSync(join(tmpdir(),'q4loop-'));
 try {
  for(const f of ['strata','BUILD.json','qwen4-dflash2.pack','Qwen4-35B-A3B-Loop.safetensors','loop-supported.json'])writeFileSync(join(root,f),'fixture');
  const loop={...cfg,qwen4_loop:join(root,'Qwen4-35B-A3B-Loop.safetensors')};
  const got=withQwen4Dflash2(loop,hw,root);
  assert.equal(got.polystrata_loop_engine,true);assert.equal(got.qwen4_loop,loop.qwen4_loop);
  assert.equal(got.args[got.args.indexOf('--spec')+1],'8');
  assert.equal(got.args[got.args.indexOf('--vram-reserve-mib')+1],'6144');assert.equal(got.env.STRATA_RAM_KEEP_GIB,'32');
  assert.equal(got.mtp,false);assert.equal(got.qwen4_mtp,undefined);
  const off=withQwen4Dflash2({...loop,drafting:'off'},hw,root);
  assert.equal(off.exe,join(root,'strata'));assert.equal(off.drafting,'off');assert.equal(off.polystrata_loop_engine,true);
  assert.throws(()=>withQwen4Dflash2({...loop,drafting:'mtp'},hw,root),/Choose DFlash2/);
  const other={...loop,backend:'cuda',drafting:'auto'};assert.equal(withQwen4Dflash2(other,hw,root),other);
 } finally {rmSync(root,{recursive:true});}
});

test('Qwen4 MTP replaces saved DFlash2 args and uses the packaged revision on reload', () => {
 const root=mkdtempSync(join(tmpdir(),'q4mtp-'));
 try {
  const rt=join(root,'mtp-20261207');
  mkdirSync(rt);
  for (const f of ['source.json','dense.bin','dense.txt','experts.bin','experts.txt']) writeFileSync(join(rt,f),'fixture');
  const stale=['--pool-workers','7','--draft','dflash2','--draft-model','old.pack','--draft-tap','block-input','--spec','8','--vram-reserve-mib','512'];
  const saved={...cfg,mtp:false,qwen4_mtp_mode:'off',drafting:'mtp',args:[...cfg.args,...stale],user_args:stale,args_written:stale};
  const launch=withQwen4Dflash2(saved,hw,root);
  assert.equal(launch.qwen4_mtp,rt);
  assert.equal(launch.mtp,true);
  for(const key of ['args','args_written','user_args']){
   assert.ok(!launch[key].includes('--draft'));
   assert.ok(!launch[key].includes('--draft-model'));
   assert.ok(launch[key].includes('--pool-workers'));
   assert.ok(launch[key].includes('512'));
  }
  assert.equal(withQwen4Dflash2(launch,hw,root).qwen4_mtp,rt);
  assert.ok(saved.user_args.includes('--draft'));
  assert.equal(withQwen4Dflash2({...saved,drafting:'auto',mtp:true,qwen4_mtp_mode:'auto'},hw,root).qwen4_mtp,rt);
  assert.equal(withQwen4Dflash2({...saved,drafting:'off'},hw,root).mtp,false);
  rmSync(join(rt,'experts.bin'));
  assert.throws(()=>withQwen4Dflash2(saved,hw,root),/incomplete/);
 } finally {rmSync(root,{recursive:true});}
});
