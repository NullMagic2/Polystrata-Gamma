import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, mkdirSync, rmSync, symlinkSync, unlinkSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {build} from 'esbuild';
import {studioLibrary,studioSelection} from '../server/studio-models.mjs';
import {configureNemoK} from '../server/model-resources.mjs';
import {ggufFixture} from './helpers/local-gguf.mjs';

function fixture(t) {
  const home=mkdtempSync(join(tmpdir(),'gamma-studio-'));
  t.after(()=>rmSync(home,{recursive:true,force:true}));
  return {home,env:{HF_HOME:join(home,'hf')}};
}
function directory(...parts) {
  const dir=join(...parts);
  mkdirSync(dir,{recursive:true});
  return dir;
}

test('shared Studio weights appear once in the regular picker and keep the split filenames', async t=>{
  const opts=fixture(t);
  const root=directory(opts.env.HF_HOME,'hub','models--unsloth--NemoChonk');
  const blobs=directory(root,'blobs');
  const snapshots=['one','two'].map(rev=>directory(root,'snapshots',rev));
  const shard=i=>'NemoChonk-UD-Q8_K_XL-0000'+i+'-of-00002.gguf';
  for (const i of [1,2]) {
    const path=join(blobs,String(i));
    ggufFixture(path,{arch:'nemochonk',splitCount:2,splitNo:i-1});
    for(const dir of snapshots) symlinkSync(path,join(dir,shard(i)));
    if(i===1) assert.deepEqual(await studioLibrary(null,opts),[]);
  }
  const head=join(snapshots[0],'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf');
  ggufFixture(head,{arch:'nemochonk'});
  const rows=await studioLibrary(null,opts);
  assert.equal(rows.length,1);
  const [row]=rows;
  assert.ok(row.ready && row.nemoK);
  assert.equal(row.display_name,'NemoChonk-UD-Q8_K_XL');
  assert.equal(JSON.stringify(row).includes(root),false);
  const bundle=await build({stdin:{contents:"export * from './src/lib/native-catalog'",resolveDir:process.cwd()},bundle:true,write:false,platform:'node',format:'esm'});
  const {nativeCatalogModels,installedCatalog}=await import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
  const catalog=nativeCatalogModels([{family:'qwen',title:'Qwen',sizes:[]}],rows);
  const [family]=installedCatalog(catalog,new Set([row.model]));
  assert.equal(family.family,'nemochonk');
  assert.equal(family.sizes[0].id,row.model);
  assert.equal(family.sizes[0].polyDraft,'mtp');
  const chosen=await studioSelection(row.studioId,null,opts);
  assert.equal(chosen.family+'-'+chosen.model,row.model);
  assert.ok(chosen.gguf_dir.endsWith(shard(1)));
  const cfg={arch:'nemochonk',backend:'hip',exe:'/engine/maya-l/maya-nemochonk',
    nemo_k:true,studio_mtp:head,drafting:'auto'};
  configureNemoK(cfg);
  assert.equal(cfg.nemo_mtp,head);
  cfg.drafting='off';
  configureNemoK(cfg);
  assert.equal(cfg.nemo_mtp,undefined);
  unlinkSync(join(blobs,'2'));
  await assert.rejects(studioSelection(row.studioId,null,opts),/missing/);
});

test('Studio exports use the normal compatibility check and exclude unrelated or external files',async t=>{
  const opts=fixture(t);
  const dir=directory(opts.home,'.unsloth','studio','exports','release');
  const file=join(dir,'MyModel.gguf');
  ggufFixture(file,{arch:'qwen4exp'});
  ggufFixture(join(dir,'mmproj-model.gguf'),{arch:'nemochonk'});
  ggufFixture(join(dir,'other.gguf'),{arch:'unsupported'});
  const outside=join(opts.home,'unrelated.gguf');
  ggufFixture(outside,{arch:'nemochonk'});
  symlinkSync(outside,join(dir,'external.gguf'));
  const preview=async path=>{assert.equal(path,file);return {file_set_status:'plausible',
    candidate_selection:{family:'qwen4-35b-a3b',model:'Q4_K_M'}};};
  assert.deepEqual(await studioLibrary(async()=>({issues:['incompatible']}),opts),[]);
  const rows=await studioLibrary(preview,opts);
  assert.equal(rows.length,1);
  const args=await studioSelection(rows[0].studioId,{importPlan:preview},opts);
  assert.equal(args.gguf_dir,file);
  assert.equal(args.family,'qwen4-35b-a3b');
  await assert.rejects(studioSelection(outside,null,opts),/missing/);
});
