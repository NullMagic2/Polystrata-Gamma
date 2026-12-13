import {reserveChoice} from '../server/native-resources.mjs';
import {capture} from '../server/native-user-args.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {qwen4GgufResources,qwen4VramReserveArgs} from '../server/qwen4.mjs';
import {qwen4WorkReserve,qwen4ConfigRamReserve} from '../server/qwen4-work-policy.mjs';
const cfg={arch:'qwen4exp_q4_lite',model_name:'qwen4-35b-a3b-ud-iq4_xs',backend:'hip',gpu:0,args:['--native','/m/trunk40-UD-IQ4_XS.gguf','--vram-reserve-mib','512','--max-context','131072'],ui_resource_profile:'work'};
const hw={ram_gb:121,cpu:{cores:8},gpus:[{index:0,vram_gb:24,uma:false}]};
const value=(args,flag)=>args[args.indexOf(flag)+1];
test('Work reaches the GGUF engine as a RAM keep environment variable and 20% VRAM headroom on a 24 GiB card',()=>{
 const before=structuredClone(cfg);const out=qwen4GgufResources(cfg,'work',hw);
 assert.ok(Number(out.env.STRATA_RAM_KEEP_GIB)>=24.2);
 out.args=qwen4VramReserveArgs(out,'work',null,hw);
 assert.equal(value(out.args,'--vram-reserve-mib'),'4915');
 assert.equal(value(out.args,'--pool-workers'),'7');
 assert.ok(!out.args.includes('--ram-reserve-mib'),'the general engine uses its own supported RAM control');
 assert.deepEqual(cfg,before,'saved config is unchanged');
});
test('SC117 Dynamic GGUF gets the same protection as official GGUF',()=>{
 const out=qwen4GgufResources({...cfg,model_name:'qwen4-35b-a3b-sc117-ud-iq4_xs'},'work',hw);
 assert.ok(Number(out.env.STRATA_RAM_KEEP_GIB)>=24.2);
});
test('Performance restores the original worker options and smaller system RAM reserve',()=>{
 const out=qwen4GgufResources(cfg,'performance',hw);
 assert.equal(out.env.STRATA_RAM_KEEP_GIB,'2');assert.ok(!out.args.includes('--pool-workers'));
 assert.deepEqual(qwen4VramReserveArgs(out,'performance',null,hw),cfg.args);
});
test('explicit user RAM and VRAM reserves take precedence and prevent a smaller resident headroom',()=>{
 const own={...cfg,env:{STRATA_RAM_KEEP_GIB:'6',STRATA_RESIDENT_HEADROOM_GIB:'4'}};
 const out=qwen4GgufResources(own,'work',hw,10);
 assert.equal(out.env.STRATA_RAM_KEEP_GIB,'10');assert.equal(out.env.STRATA_RESIDENT_HEADROOM_GIB,'10');
 assert.equal(value(qwen4VramReserveArgs(out,'work',3072,hw),'--vram-reserve-mib'),'3072');
 assert.equal(qwen4GgufResources(own,'work',hw).env.STRATA_RAM_KEEP_GIB,'6');
});
test('an explicit engine RAM flag is honored; a saved Performance choice survives a load without fresh UI arguments',()=>{
 const own={...cfg,args:[...cfg.args,'--ram-keep-gib','7']};assert.equal(qwen4GgufResources(own,'work',hw).env.STRATA_RAM_KEEP_GIB,'7');
 assert.equal(qwen4GgufResources({...cfg,ui_resource_profile:'performance'},undefined,hw).env.STRATA_RAM_KEEP_GIB,'2');
});
test('standalone and Metal do not receive unsupported GGUF engine controls',()=>{
 const native={...cfg,model_name:'qwen4-35b-a3b-balanced',args:['--model','/m/Qwen4-35B-A3B-Balanced.strata']};
 assert.equal(qwen4GgufResources(native,'work',hw),native);
 const mac={...cfg,backend:'metal'};assert.equal(qwen4GgufResources(mac,'work',hw),mac);
});
test('shared memory is reserved as RAM, without also reserving GPU memory by default',()=>{
 assert.deepEqual(qwen4WorkReserve('work',64,64,null,null,true),{ramGiB:13107/1024,gpuMiB:0});
});

test('custom GPU reserves below, above, and equal to zero beat the profile on Work and Performance',()=>{
 for(const profile of ['work','performance'])for(const custom of [0,512,1024,2048,6144]){
  const args=qwen4VramReserveArgs(cfg,profile,custom,hw);
  assert.equal(value(args,'--vram-reserve-mib'),String(custom));
  assert.equal(args.filter(a=>a==='--vram-reserve-mib').length,1);
  assert.equal(qwen4WorkReserve(profile,121,24,null,custom).gpuMiB,custom);
 }
});
test('custom RAM reserves below and above the default beat both profiles and agree with the forecast',()=>{
 for(const profile of ['work','performance'])for(const custom of [6,32]){
  const own={...cfg,env:{STRATA_RAM_KEEP_GIB:String(custom)}};
  const reserve=qwen4ConfigRamReserve(own);
  assert.equal(qwen4GgufResources(own,profile,hw).env.STRATA_RAM_KEEP_GIB,String(custom));
  assert.equal(qwen4WorkReserve(profile,121,24,reserve).ramGiB,custom);
  assert.equal(qwen4GgufResources(own,profile,hw,12).env.STRATA_RAM_KEEP_GIB,'12');
 }
});
test('a standalone RAM reserve and a custom resident headroom are recognized by the shared resolver',()=>{
 assert.equal(qwen4ConfigRamReserve({...cfg,args:[...cfg.args,'--ram-reserve-mib','10240']}),10);
 assert.equal(qwen4ConfigRamReserve({...cfg,env:{STRATA_RESIDENT_HEADROOM_GIB:'9'}}),9);
 assert.equal(qwen4ConfigRamReserve({...cfg,env:{STRATA_RAM_KEEP_GIB:'8'}},16),16);
});

test('mixed reserve flag spellings normalize to one supported option without overriding the custom number',()=>{
 const mixed={...cfg,args:[...cfg.args,'--vram-reserve','8192']};
 const args=qwen4VramReserveArgs(mixed,'work',512,hw);
 assert.equal(value(args,'--vram-reserve-mib'),'512');
 assert.equal(args.filter(a=>a==='--vram-reserve-mib').length,1);assert.ok(!args.includes('--vram-reserve'));
});

test('saved and hand-edited standalone GPU reserves use the same precedence as the GGUF settings field',()=>{
 for(const custom of [0,512,6144]){
  const native={...cfg,model_name:'qwen4-35b-a3b-balanced',args:['--model','/m/Balanced.strata','--vram-reserve',String(custom)],user_args:['--vram-reserve',String(custom)]};
  const asked=reserveChoice(native,hw).asked;
  assert.equal(asked,custom);assert.equal(value(qwen4VramReserveArgs(native,'work',asked,hw),'--vram-reserve'),String(custom));
  const edited={...native,user_args:[],args_written:['--model','/m/Balanced.strata']};
  assert.equal(reserveChoice({...edited,user_args:capture(edited)},hw).asked,custom);
 }
});
