import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createNativeControl } from '../server/native-control.mjs';
import { offloadLaunch, withEngram, engramBytes, engramChoices, contextWindow, withContext } from '../server/poly-resources.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

// Minimal GGUF with a single 128-element Q4_0 row (72 payload bytes).
function table(file,name='per_layer_token_embd.weight') {
  const buf = Buffer.alloc(256);
  buf.write('GGUF');
  buf.writeUInt32LE(3,4);
  buf.writeBigUInt64LE(1n,8);
  buf.writeBigUInt64LE(BigInt(name.length),24);
  buf.write(name,32);
  const pos = 32+name.length;
  buf.writeUInt32LE(2,pos);
  buf.writeBigUInt64LE(128n,pos+4);
  buf.writeBigUInt64LE(1n,pos+12);
  buf.writeUInt32LE(2,pos+20);
  writeFileSync(file,buf);
}

test('a successful Poly load remembers both choices without rewriting the default cache flags', async () => {
  const f = nativeFixture();
  const read = path => JSON.parse(readFileSync(path, 'utf8'));
  try {
    const path = join(f.repo,'strata-iq2_xs.json');
    const config = {...read(path),exe:'/engine/strata-poly',backend:'cuda',arch:'qwen4exp'};
    const file = join(f.repo,'test.gguf');
    table(file);
    config.args.push('--model',file,'--kv-whole','--ple-mmap');
    writeFileSync(path,JSON.stringify(config));
    await f.control.refresh(true);
    const model = 'iq2_xs';
    const choices = {context_io:'ram50',engram_io:'direct'};
    const job = await finishJob(f.control, f.control.operation('load',{model,values:choices}).id);
    assert.equal(job.state,'done',job.error);
    const {args,env} = read(f.control.resolveInstance(job.result.instanceId).configPath);
    assert.equal(args[args.indexOf('--kv-resident')+1],'16384');
    assert.equal(args[args.indexOf('--max-context')+1],'32768');
    assert.ok(args.includes('--ple-direct') && !args.includes('--kv-whole') && !args.includes('--ple-mmap'));
    const saved = read(path);
    assert.deepEqual(saved.args,config.args);
    assert.equal(saved.env.STRATA_PLE_CACHE_ROWS,undefined);
    assert.equal(saved.context_io,'ram50');
    assert.equal(saved.engram_io,'direct');
    await f.control.refresh(true);
    const row = f.control.state().installed.models.find(m=>m.model===model);
    assert.equal(row.engramBytes,72);
    assert.equal(row.contextMode,'ram50');
    assert.equal(row.engramMode,'direct');
  } finally {
    await f.cleanup();
  }
});

test('Flash Next streams Auto Engram without preloading a RAM prefix, including on a saved Slate launch', async t => {
  const f = nativeFixture();
  const key = 'POLYSTRATA_QWEN4_DFLASH2_DIR';
  const old = process.env[key];
  t.after(() => {
    if (old === undefined) delete process.env[key];
    else process.env[key] = old;
    return f.cleanup();
  });
  process.env[key] = f.repo;
  const exe = join(f.repo,'strata-flash-next');
  writeFileSync(exe,'fixture');
  writeFileSync(join(f.repo,'BUILD.json'), JSON.stringify({engram_ssd_bytes:true}));
  const shard = join(f.repo,'engram.gguf');
  table(shard);
  const hw = {ram_gb:121,engine_vendor:'amd',gpus:[{index:0,vendor:'amd',arch:'gfx1100',vram_gb:24,reservation_driver:'slate_xtx_7900'}]};
  const cfg = {
    model_name:'swift-qwen3.8-flash-next-custom-thinkingcap', backend:'hip', exe,
    ui_resource_profile:'work', engram_io:'auto', context_io:'auto',
    args:['--max-context','131072','--kv-resident','32768','--ple-gguf',shard,'--ple-io','mmap'],
    env:{GAMMA_ENGRAM_SSD_BYTES:'auto',STRATA_RAM_KEEP_GIB:'1'}
  };
  const before = structuredClone(cfg);
  const out = offloadLaunch(cfg,{},hw,cfg,null);
  assert.equal(out.env.GAMMA_ENGRAM_SSD_BYTES,undefined);
  assert.equal(out.args[out.args.indexOf('--ple-io')+1],'direct');
  assert.ok(!out.args.includes('mmap'));
  assert.equal(out.args[out.args.indexOf('--max-context')+1],'131072');
  assert.equal(out.args[out.args.indexOf('--kv-resident')+1],'32768');
  const keep = Math.ceil(121*1024*.2);
  assert.equal(Number(out.env.STRATA_RAM_KEEP_GIB)*1024,keep);
  assert.equal(Number(out.env.STRATA_RESIDENT_HEADROOM_GIB)*1024,keep);
  assert.equal(out.args[out.args.indexOf('--conversation-cache-min-free-mib')+1],String(keep));
  assert.equal(out.env.GAMMA_OFFLOAD_KEEP_MIB,String(keep));
  const performance = offloadLaunch({...cfg,ui_resource_profile:'performance'}, {},hw,cfg,1);
  assert.equal(performance.env.GAMMA_OFFLOAD_KEEP_MIB,String(Math.ceil(121*1024*.1)));
  const manual = offloadLaunch(cfg,{engram_io:'ssd0'},hw,cfg,32);
  assert.equal(manual.env.GAMMA_ENGRAM_SSD_BYTES,'0');
  assert.equal(manual.env.STRATA_RAM_KEEP_GIB,'32');
  assert.deepEqual(cfg,before);

  // Replay through the launcher, including the work-mode expert budget.
  const path = join(f.repo,'strata-iq3_s.json');
  const args = [...cfg.args,'--resident-budget-gib','47'];
  const saved = {...JSON.parse(readFileSync(path)),...cfg,args,args_written:args,ui_budget_work_gib:40,env:{}};
  writeFileSync(path,JSON.stringify(saved));
  f.setHardware(hw);
  await f.control.refresh(true);
  const job = await finishJob(f.control, f.control.operation('load',{model:'iq3_s',resourceProfile:'work'}).id);
  assert.equal(job.state,'done',job.error);
  const run = JSON.parse(readFileSync(f.control.resolveInstance(job.result.instanceId).configPath));
  assert.equal(run.args[run.args.indexOf('--resident-budget-gib')+1],'40');
  assert.equal(run.args[run.args.indexOf('--ple-io')+1],'direct');
  assert.equal(run.env.GAMMA_ENGRAM_SSD_BYTES,undefined);
  assert.equal(run.env.GAMMA_OFFLOAD_KEEP_MIB,String(keep));
  const disk = JSON.parse(readFileSync(path));
  assert.equal(disk.args[disk.args.indexOf('--resident-budget-gib')+1],'47');
});

test('a split GGUF offers exact maximum plus whole GiB values below it, on compatible engines only',async () => {
  const f = nativeFixture();
  const old = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  try {
    const first = join(f.repo,'model-00001-of-00002.gguf');
    const last = join(f.repo,'model-00002-of-00002.gguf');
    table(first,'other.weight');
    table(last);
    process.env.POLYSTRATA_QWEN4_DFLASH2_DIR = f.repo;
    writeFileSync(join(f.repo,'BUILD.json'), JSON.stringify({engram_ssd_bytes:true}));
    for (const name of ['strata','strata-poly','strata-flash-next']) writeFileSync(join(f.repo,name),'fixture');
    const hw = {gpus:[{arch:'gfx1100',index:0}]};
    const cfg = {exe:join(f.repo,'strata-poly'),arch:'qwen4exp',backend:'hip',args:['--model',first]};
    const native = {...cfg,exe:'component:strata-q4-lite',args:['--native-dense-gguf',first,'--ple-gguf',last]};
    const flash = {...native,exe:'component:strata-engine',args:['--ple-gguf',last]};
    for (const model of [cfg,native,flash]) {
      assert.equal(engramBytes(model),72);
      assert.deepEqual(engramChoices(model,hw),['auto','direct','mmap','ssd0']);
      assert.equal(withEngram(model,'ssd0',hw).env.GAMMA_ENGRAM_SSD_BYTES,'0');
      assert.throws(()=>withEngram(model,'ssd1',hw));
      assert.throws(()=>withEngram(model,'ssd-1',hw));
      assert.equal(withEngram(model,'direct',hw).env?.GAMMA_ENGRAM_SSD_BYTES,undefined);
    }
    for (const model of [cfg,native,flash]) {
      const base = {...model,args:[...model.args,'--max-context','393216','--kv-whole']};
      const automatic = offloadLaunch(base,{},hw,base,24);
      assert.equal(automatic.env.GAMMA_OFFLOAD_KEEP_MIB,'24576');
      assert.equal(automatic.env.GAMMA_OFFLOAD_BUDGET_MIB,'0');
      assert.equal(automatic.env.GAMMA_ENGRAM_SSD_BYTES,undefined);
      if (model === cfg) assert.ok(automatic.args.includes('--ple-direct'));
      else assert.equal(automatic.args[automatic.args.indexOf('--ple-io')+1],'direct');
      if (model === cfg) {
        assert.deepEqual(automatic.args.slice(-4),['--kv-block-cache','4096','--kv-block-stage-above','32768']);
        assert.ok(!automatic.args.includes('--kv-resident'));
        const manual = offloadLaunch(base,{context_io:'ram32'},hw,base,24);
        assert.ok(!manual.args.includes('--kv-block-cache'));
        assert.equal(manual.args[manual.args.indexOf('--kv-resident')+1],'32768');
        const direct = offloadLaunch(base,{engram_io:'direct'},hw,base,24,8192);
        assert.ok(direct.args.includes('--kv-block-cache'));
        assert.equal(direct.env.GAMMA_OFFLOAD_BUDGET_MIB,'8192');
        for (const user_args of [['--kv-whole'],['--kv-resident','65536'],['--kv','bf16'],['--layer-split','0,1']]) {
          const launched = offloadLaunch({...base,user_args},{},hw,base,24);
          assert.ok(!launched.args.includes('--kv-block-cache'));
          assert.deepEqual(launched.user_args,user_args);
        }
      } else {
        assert.equal(automatic.args[automatic.args.indexOf('--kv-resident')+1],'32768');
      }
      assert.equal(automatic.args[automatic.args.indexOf('--max-context')+1],'393216');
      assert.ok(!automatic.args.includes('--kv-whole'));
      const explicit = offloadLaunch(base,{context_io:'gpu',engram_io:'ssd0'},hw,base,null,8192);
      assert.equal(explicit.env.GAMMA_OFFLOAD_BUDGET_MIB,'8192');
      assert.equal(explicit.env.GAMMA_ENGRAM_SSD_BYTES,'0');
      assert.ok(explicit.args.includes('--kv-whole') || explicit.args[explicit.args.indexOf('--kv-resident')+1]==='0');
      assert.ok(base.args.includes('--kv-whole'));
      assert.equal(base.env,undefined);
    }
    assert.equal(contextWindow(native),32768);
    assert.equal(contextWindow({...native,exe:'strata-q4-lite'}),undefined);
    assert.equal(engramChoices(native,{gpus:[]}).includes('ssd0'),false);
  } finally {
    if (old===undefined) delete process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
    else process.env.POLYSTRATA_QWEN4_DFLASH2_DIR=old;
    await f.cleanup();
  }
});

test('the picker caps context by model and offloads without shortening the conversation',async()=>{
  const {build} = await import('esbuild');
  const out=await build({entryPoints:['src/lib/offload-options.ts'],bundle:true,write:false,format:'esm',plugins:[{
    name:'test-tr',setup(b){b.onResolve({filter:/i18n$/},()=>({path:'tr',namespace:'stub'}));b.onLoad({filter:/.*/,namespace:'stub'},()=>({contents:'export const tr=s=>s;'}));}
  }]});
  const {contextSizes,offloadOptions}=await import('data:text/javascript;base64,'+Buffer.from(out.outputFiles[0].contents).toString('base64'));
  assert.deepEqual(contextSizes([8192,262144,524288],262144),[8192,262144]);
  assert.deepEqual(contextSizes([8192,262144],1048576),[8192,262144,393216,524288,1048576]);
  for (const n of [131072,262144,393216,524288,1048576]) {
    const cfg={exe:'strata-poly',arch:'qwen4exp',backend:'hip',args:['--max-context',String(n),'--kv-whole']};
    const opts=offloadOptions('context_io',undefined,{contextWindow:8192},n);
    const split=opts.find(o=>o.value==='ram32');
    assert.equal(split.label,(n/1024-32)+'K RAM · 32K GPU');
    for (const o of opts) {
      const {args}=withContext(cfg,o.value);
      assert.equal(args[args.indexOf('--max-context')+1],String(n));
      if (args.includes('--kv-resident')) {
        const resident=Number(args[args.indexOf('--kv-resident')+1]);
        assert.equal(o.label,(n-resident)/1024+'K RAM · '+resident/1024+'K GPU');
        assert(!args.includes('--kv-whole'));
      }
    }
  }
});

test('custom offload budget persists globally, rejects oversized values and resets to 40%',async()=>{
  const f=nativeFixture();
  try {
    const {maxMiB,defaultMiB,mib}=f.control.offloadBudget();
    assert.equal(mib,null);
    assert.ok(Math.abs(defaultMiB-maxMiB*4/9)<1);
    for(const bad of [0,-1,1.3,'4096',maxMiB+1]) assert.throws(()=>f.control.saveOffloadBudget(bad));
    f.control.saveOffloadBudget(maxMiB);
    const restart=createNativeControl({directory:f.directory,defaultRepo:f.repo});
    assert.equal(restart.state().offloadBudget.mib,maxMiB);
    restart.saveOffloadBudget(null);
    assert.equal(createNativeControl({directory:f.directory,defaultRepo:f.repo}).offloadBudget().mib,null);
  } finally {await f.cleanup();}
});
