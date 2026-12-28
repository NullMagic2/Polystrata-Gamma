import test from 'node:test';
import assert from 'node:assert/strict';
import {copyFileSync,mkdirSync,mkdtempSync,rmSync,symlinkSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {configureNemoK,isUnmigratedNemoK,nemoK,nemoHeadReady,polyReaderKind} from '../server/model-resources.mjs';

function makeNemoGguf(path, tensors, arch = 'nemochonk') {
  const str = s => { const b = Buffer.from(s, 'utf8'); const l = Buffer.alloc(8); l.writeBigUInt64LE(BigInt(b.length)); return Buffer.concat([l, b]); };
  const head = Buffer.alloc(24);
  head.write('GGUF', 0);
  head.writeUInt32LE(3, 4);
  head.writeBigUInt64LE(BigInt(tensors.length), 8);
  head.writeBigUInt64LE(1n, 16);
  const kvType = Buffer.alloc(4); kvType.writeUInt32LE(8);
  const parts = [head, str('general.architecture'), kvType, str(arch)];
  let offset = 0;
  const blockBytes = {0:[1,4],1:[1,2],8:[32,34],10:[256,84],11:[256,110],12:[256,144],14:[256,210],17:[256,74],21:[256,110],23:[256,136],30:[1,2],39:[32,17]};
  for (const [name, type, width = 256] of tensors) {
    const [bw, bb] = blockBytes[type];
    const meta = Buffer.alloc(4 + 8 + 4 + 8);
    meta.writeUInt32LE(1, 0);
    meta.writeBigUInt64LE(BigInt(width), 4);
    meta.writeUInt32LE(type, 12);
    meta.writeBigUInt64LE(BigInt(offset), 16);
    parts.push(str(name), meta);
    offset += Math.ceil(((width / bw) * bb) / 32) * 32;
  }
  const hdr = Buffer.concat(parts);
  const pad = Buffer.alloc((32 - (hdr.length % 32)) % 32);
  writeFileSync(path, Buffer.concat([hdr, pad, Buffer.alloc(Math.max(32, offset))]));
}

const file = 'NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-00001-of-00002.gguf';
const config = {model_name:'nemochonk-hf-78117092dad11f72', backend:'hip', arch:'nemochonk',
  exe:'/app/engine-poly/maya-nemochonk', args:['--model', file], drafting:'off'};

test('NemoChonk Hub installs and catalog shard names select only compatible K formats',()=>{
  assert.ok(nemoK(config));
  assert.ok(nemoK({...config,args:['--model','mistralai.NemoChonk-Nano-95B-A7B-Preview.f16.gguf.Q6_K.gguf-00001-of-00006.gguf']}));
  for (const quant of ['UD-Q4_K_XL','UD-Q8_K_XL']) {
    const saved = {...config,args:['--model',file.replace('Q4_K_M',quant)]};
    configureNemoK(saved);
    assert.equal(saved.exe,'/app/engine-poly/maya-l/maya-nemochonk');
    assert.equal(saved.drafting,'off');
    assert.equal(saved.nemo_mtp,undefined);
  }
  for (const quant of ['UD-Q5_K_XL','Q3_K_M','Q5_K_M','IQ4_XS','Q8_0','MXFP4_MOE'])
    assert.equal(nemoK({...config,args:['--model',file.replace('Q4_K_M',quant)]}),false);
  assert.equal(nemoK({...config,arch:'qwen4exp'}),false);
});

test('NemoChonk GGUF tensor inspection detects custom MXFP4/K builds like Abliterated-APEX-Quality and migrates drafting', t=>{
  const root = mkdtempSync(join(tmpdir(), 'gamma-nemo-apex-'));
  const key = 'POLYSTRATA_QWEN4_DFLASH2_DIR', old = process.env[key];
  process.env[key] = root;
  t.after(() => { if (old === undefined) delete process.env[key]; else process.env[key] = old; rmSync(root, {recursive:true}); });
  const apex = join(root, 'NemoChonk-Nano-95B-A7B-Abliterated-APEX-Quality.gguf');
  makeNemoGguf(apex, [
    ['token_embd.weight', 14, 256],
    ['blk.0.attn_q.weight', 8, 256],
    ['blk.2.ffn_up_exps.weight', 39, 256],
    ['blk.2.ffn_down_exps.weight', 39, 256],
  ]);
  const head = join(root, 'mtp-nemochonk-preview-07bc6cda.gguf');
  writeFileSync(head, 'fixture');
  const legacy = {
    model_name: 'nemochonk-hf-69644f1782c53fcc',
    backend: 'hip',
    arch: 'nemochonk',
    exe: '/app/engine-poly/maya-nemochonk',
    args: ['--model', apex, '--max-context', '131072'],
    mtp: false,
    drafting: 'off',
  };
  assert.equal(nemoK(legacy), true);
  assert.equal(isUnmigratedNemoK(legacy), true);
  assert.equal(polyReaderKind(legacy), 'nemoVision');
  configureNemoK(legacy);
  assert.equal(legacy.exe, '/app/engine-poly/maya-l/maya-nemochonk');
  assert.equal(legacy.nemo_k, true);
  assert.equal(legacy.drafting, 'auto');
  assert.equal(legacy.mtp, true);
  assert.equal(legacy.nemo_mtp, head);
  assert.equal(isUnmigratedNemoK(legacy), false);
  // Once migrated, an explicit Off choice stays Off.
  legacy.drafting = 'off';
  configureNemoK(legacy);
  assert.equal(legacy.drafting, 'off');
  assert.equal(legacy.nemo_mtp, undefined);

  // IQ4_XS / IQ3_S / Q3_K experts with supported Q4_K/Q6_K token_embd ALSO run on Maya-L 1.2.35-gamma with MTP drafting.
  const iq4 = join(root, 'NemoChonk-Custom-IQ4_XS.gguf');
  makeNemoGguf(iq4, [['token_embd.weight', 12, 256], ['blk.0.attn_q.weight', 23, 256], ['blk.2.ffn_up_exps.weight', 23, 256], ['blk.2.ffn_down_exps.weight', 21, 256]]);
  assert.equal(nemoK({...config, args:['--model', iq4]}), true);

  // Built-in MTP block (blk.40.*) does not require external --mtp file.
  const builtin = join(root, 'NemoChonk-Custom-BuiltInMTP.gguf');
  makeNemoGguf(builtin, [['token_embd.weight', 14, 256], ['blk.2.ffn_up_exps.weight', 39, 256], ['blk.40.nextn.eh_proj.weight', 30, 256]]);
  const builtinCfg = {...config, args:['--model', builtin], drafting:'mtp'};
  configureNemoK(builtinCfg);
  assert.equal(builtinCfg.exe, '/app/engine-poly/maya-l/maya-nemochonk');
  assert.equal(builtinCfg.nemo_mtp, undefined);
  assert.equal(nemoHeadReady(builtinCfg), true);

  // Unsupported Q3_K token_embd or Q8_0-only routed experts stay on the fallback engine.
  const q3 = join(root, 'NemoChonk-Custom-Small.gguf');
  makeNemoGguf(q3, [['token_embd.weight', 11, 256], ['blk.2.ffn_up_exps.weight', 11, 256]]);
  assert.equal(nemoK({...config, args:['--model', q3]}), false);
  const q8only = join(root, 'NemoChonk-Custom-Full8.gguf');
  makeNemoGguf(q8only, [['token_embd.weight', 8, 256], ['blk.2.ffn_up_exps.weight', 8, 256]]);
  assert.equal(nemoK({...config, args:['--model', q8only]}), false);
});

test('Maya-L vision reuses verified Studio links, rejects stale files and keeps the text engine separate',async t=>{
  const root=mkdtempSync(join(tmpdir(),'gamma-nemo-vision-'));
  const key='POLYSTRATA_QWEN4_DFLASH2_DIR', old=process.env[key];
  process.env[key]=root;
  t.after(()=>{if(old===undefined)delete process.env[key];else process.env[key]=old;rmSync(root,{recursive:true});});
  for(const dir of ['host/server','integrations','weights/UD-Q8_K_XL','bin/maya-l','shared'])
    mkdirSync(join(root,dir),{recursive:true});
  const name='mmproj-F16.gguf', bytes=Buffer.from('test projector');
  const pin={name,bytes:bytes.length,sha256:createHash('sha256').update(bytes).digest('hex')};
  writeFileSync(join(root,'integrations/model-resources.json'),JSON.stringify({nemoVision:{prefix:'shared',files:[pin]}}));
  const module=join(root,'host/server/model-resources.mjs');
  copyFileSync(new URL('../server/gguf.mjs',import.meta.url),join(root,'host/server/gguf.mjs'));
  copyFileSync(new URL('../server/native-user-args.mjs',import.meta.url),join(root,'host/server/native-user-args.mjs'));
  copyFileSync(new URL('../server/model-capabilities.mjs',import.meta.url),join(root,'host/server/model-capabilities.mjs'));
  copyFileSync(new URL('../server/model-resources.mjs',import.meta.url),module);
  const {preparePolyReader}=await import(pathToFileURL(module));
  const exe=join(root,'bin/maya-l/maya-nemochonk');
  writeFileSync(exe,'',{mode:0o755});
  const model=join(root,'weights/UD-Q8_K_XL',file.replace('Q4_K_M','UD-Q8_K_XL'));
  const cfg={...config,exe:join(root,'bin/maya-nemochonk'),args:['--model',model]};
  const blob=join(root,'blob'),cached=join(root,'shared',name);
  writeFileSync(blob,bytes);
  symlinkSync(blob,join(root,'weights',name));
  assert.equal(polyReaderKind(cfg),'nemoVision');
  assert.equal(polyReaderKind(config),'nemoVision');
  assert.equal(polyReaderKind({...cfg,args:['--model','NemoChonk-IQ2_S.gguf']}),undefined);
  assert.deepEqual(await preparePolyReader(cfg,'nemoVision'),{exe,model,mmproj:blob,gpu:true,embedded:true});
  writeFileSync(blob,Buffer.alloc(bytes.length));
  writeFileSync(cached,bytes);
  assert.equal((await preparePolyReader(cfg,'nemoVision')).mmproj,cached);
});

test('MTP is separate, Auto reuses a cached head, Off omits it', t=>{
  const key='POLYSTRATA_QWEN4_DFLASH2_DIR', old=process.env[key];
  const root=mkdtempSync(join(tmpdir(),'gamma-mtp-'));
  process.env[key]=root;
  t.after(()=>{if(old===undefined)delete process.env[key];else process.env[key]=old;rmSync(root,{recursive:true});});
  const cfg={...config,drafting:'auto'};
  configureNemoK(cfg);
  assert.equal(cfg.exe,'/app/engine-poly/maya-l/maya-nemochonk');
  assert.equal(cfg.nemo_mtp,undefined);
  cfg.drafting='mtp';
  assert.throws(()=>configureNemoK(cfg),/incomplete/);
  const head=join(root,'mtp-nemochonk-preview-07bc6cda.gguf');
  writeFileSync(head,'fixture');
  assert.ok(nemoHeadReady());
  for(const mode of ['mtp','auto','off']){
    cfg.drafting=mode;
    configureNemoK(cfg);
    assert.equal(cfg.nemo_mtp,mode==='off'?undefined:head);
    assert.deepEqual(cfg.args,config.args);
  }
});

test('NemoChonk offers three native levels and preserves them through agent selection', async ()=>{
  const {NEMO_EFFORT_MENU, isNemoChonk, nemoEffortLabel, nemoEffortWord} = await import('../server/nemochonk-effort.mjs');
  const {buildProfile,effortOf} = await import('../server/agent/profile.mjs');
  assert.deepEqual(NEMO_EFFORT_MENU,['Low','High','Max']);
  assert.deepEqual(['Off','Medium','High','X-High'].map(nemoEffortLabel),['Low','Low','High','Max']);
  assert.equal(isNemoChonk({arch:'qwen4exp',modelId:'thinkingcap-qwen4'}),false);
  for (const local of [{arch:'nemochonk',modelId:'custom-name'}, {modelId:'nemochonk-studio-abc'}]) {
    assert.ok(isNemoChonk(local));
    const profile=buildProfile({local:[{id:'test',baseUrl:'http://localhost:1/v1',context:131072,...local}]});
    const entries=JSON.parse(profile.patch.slice(profile.patch.indexOf('\n')+1));
    const providers=entries.find(e=>e.id==='llm-pi-ai').config.providers;
    const efforts=Object.values(providers)[0].models[0].reasoningEfforts;
    for (const level of NEMO_EFFORT_MENU) {
      assert.equal(efforts[effortOf(level)],level.toLowerCase());
      assert.equal(nemoEffortWord(level),level.toLowerCase());
    }
  }
});
