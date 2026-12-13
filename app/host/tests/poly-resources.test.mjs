import test from 'node:test';
import assert from 'node:assert/strict';
import {build} from 'esbuild';
import {fileURLToPath} from 'node:url';
import {flagValue} from '../server/native-user-args.mjs';
import {validateNativeSettings} from '../server/native-settings.mjs';
import {polyResources, engramMode, withEngram} from '../server/poly-resources.mjs';

const poly = {exe:'/engine/strata-poly',arch:'qwen4exp',backend:'hip',gpu:0,args:['--model','model.gguf','--kv-whole']};
const card = {vendor:'amd',index:0,usable:true,vram_gb:24,reservation_driver:'amdgpu'};
const hw = {ram_gb:121,gpus:[card,{...card,index:1,reservation_driver:'slate_xtx_7900'}]};
const vram = '--vram-reserve-mib';
const floor = '--conversation-cache-min-free-mib';
const work = {resourceProfile:'work'};

test('Poly applies the display reserve across architectures and only bypasses it on the selected Slate card',()=>{
  for (const arch of ['qwen4exp','glm','deepseek']) {
    const cfg={...poly,arch};
    const saved=structuredClone(cfg);
    const launch=polyResources(cfg,work,hw);
    assert.equal(flagValue(launch.args,vram),'4915');
    assert.equal(flagValue(launch.args,floor),'24781');
    assert.ok(!launch.args.includes('--pool-workers'));
    assert.equal(flagValue(polyResources({...cfg,gpu:1},work,hw).args,vram),'0');
    assert.equal(flagValue(polyResources(cfg,{resourceProfile:'performance'},hw).args,vram),'1024');
    assert.deepEqual(cfg,saved);
  }
});
test('manual limits win, including zero, and the launch copy has only one value',()=>{
  const cfg={...poly,user_args:[vram,'3011','--other','1']};
  for (const n of [0,6077,undefined]) {
    const o=polyResources(cfg,{...work,values:{vram_reserve_mib:n}},hw,32);
    assert.equal(flagValue(o.args,vram),String(n??3011));
    assert.equal(flagValue(o.args,floor),'32768');
    assert.deepEqual(o.user_args,['--other','1']);
  }
  assert.equal(flagValue(cfg.user_args,vram),'3011');
});
test('Engram uses the correct engine syntax and never applies to an unrelated MoE',()=>{
  const other={...poly,arch:'glm'};
  assert.equal(engramMode(other),undefined);
  assert.equal(withEngram(other,'direct'),other);
  for(const exe of ['component:strata-engine','component:strata-q4-lite','/bin/strata','/bin/strata-flash-next','/bin/strata-q4-lite']){
    const cfg={exe,args:['--ple-gguf','x.gguf','--ple-io','ram']};
    assert.equal(engramMode(cfg),'auto');
    assert.equal(withEngram(cfg,'auto'),cfg);
    for(const mode of ['direct','mmap']){
      assert.deepEqual(withEngram(cfg,mode).args,['--ple-gguf','x.gguf','--ple-io',mode]);
      assert.equal(validateNativeSettings({engram_io:mode}).engram_io,mode);
    }
  }
  const cfg=polyResources(poly,work,hw);
  assert.ok(withEngram(cfg,'auto').args.includes('--ple-direct'));
  const mapped=withEngram(withEngram(cfg,'direct'),'mmap');
  assert.ok(mapped.args.includes('--ple-mmap'));
  assert.ok(!mapped.args.includes('--ple-direct'));
  assert.equal(withEngram(mapped,'auto'),mapped);
});
test('both drafting menus expose matched external, native and named-only drafters',async()=>{
  const entry=fileURLToPath(new URL('../src/lib/drafting.ts',import.meta.url));
  const bundle=await build({entryPoints:[entry],bundle:true,write:false,format:'esm'});
  const {draftingChoices}=await import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].text).toString('base64'));
  for(const name of ['thinkingcap-qwen4','qwen4-gsq','future-matched-family']){
    assert.deepEqual(draftingChoices(name,false,'gguf','mtp',true),['auto','mtp','dflash2','off']);
    assert.ok(!draftingChoices(name,true,'gguf','mtp',false).includes('dflash2'));
  }
  for(const name of ['qwen','gyro','unsloth','coder','inkling-2-mini'])
    assert.ok(draftingChoices(name,true).includes('dflash2'));
  assert.deepEqual(draftingChoices('hy4-flash',true,'gguf'),['auto','mtp','off']);
  assert.deepEqual(draftingChoices('hy4-flash',true,'strata'),['auto','dfly2','off']);
  assert.equal(draftingChoices('unknown',true),null);
});
test('Hy4 direct reads use the reader of the selected format, without Flash-Next switches',()=>{
  const native={arch:'hy4flash',args:['--engram','table.strata'],env:{OTHER:'1'}};
  const gguf={arch:'hy4-flash',args:['--native','file.gguf']};
  assert.equal(withEngram(native,'auto'),native);
  assert.deepEqual(withEngram(native,'direct').env,{OTHER:'1',HY4_ENGRAM_ODIRECT:'1'});
  assert.throws(()=>withEngram(native,'mmap'),/Unsupported/);
  for (const mode of ['direct','mmap']) {
    const out=withEngram(gguf,mode);
    assert.equal(out.env.STRATA_HY4_FLASH_ENGRAM_IO,mode);
    assert.deepEqual(out.args,gguf.args);
  }
  const split={exe:'component:strata-engine',model_name:'qwen3.8-flash-next-iq3_s',args:['--native','shard1.gguf']};
  assert.ok(withEngram(split,'direct').args.includes('--ple-io'));
  assert.equal(engramMode({...split,args:['--no-ple']}),undefined);
});
