import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readdir, rm, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { downloadHub, hubReceipts, hubSelection, modelFiles, searchHub } from '../server/hugging-face.mjs';

const repo='example/Model-GGUF', revision='a'.repeat(40);
const data=Buffer.from('GGUF fixture');
const entry=(rfilename,content=data)=>({rfilename,size:content.length,lfs:{sha256:createHash('sha256').update(content).digest('hex')}});
const parts=[entry('Q4/x-00002-of-00002.gguf'),entry('Q4/x-00001-of-00002.gguf')];
const selection={repo,revision,path:parts[1].rfilename};
const metadata=()=>Response.json({sha:revision,siblings:parts});
const fetcher=async url=>url.includes('/api/') ? metadata() : new Response(data);
async function sandbox(t){
 const root=await mkdtemp(join(tmpdir(),'gamma-hub-'));
 t.after(()=>rm(root,{recursive:true,force:true}));
 return root;
}

test('catalog filters both families and versions, leaving the complete catalog intact',async()=>{
 const {build}=await import('esbuild');
 const bundle=await build({stdin:{contents:"export {installedCatalog} from './src/lib/native-catalog'",resolveDir:process.cwd()},treeShaking:true,bundle:true,write:false,format:'esm',platform:'node'});
 const {installedCatalog}=await import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
 const families=[{family:'A',sizes:[{id:'1'},{id:'2',files_on_disk:true}]},{family:'B',sizes:[{id:'3'}]}];
 assert.deepEqual(installedCatalog(families,new Set(['1'])),[{family:'A',sizes:[{id:'1'}]}]);
 assert.deepEqual(installedCatalog(families,new Set()),[]);
 assert.equal(families[0].sizes.length,2);
});

test('public search, repository links and no arbitrary URL requests',async()=>{
 const result=await searchHub('qwen & demo',async url=>{
  const target=new URL(url);
  assert.equal(target.hostname,'huggingface.co');
  assert.equal(target.searchParams.get('search'),'qwen & demo');
  return Response.json([{id:repo,downloads:9},{id:'priv/x',private:true},{id:'gated/x',gated:'auto'}]);
 });
 assert.deepEqual(result.results,[{id:repo,downloads:9}]);
 assert.equal((await searchHub('https://huggingface.co/'+repo+'/tree/main',fetcher)).repo,repo);
 for(const bad of ['https://example.org/user/model','../escape','user/../../bad','file:///tmp/model']){
  await assert.rejects(searchHub(bad,()=>assert.fail('unexpected request')),/Invalid/);
 }
});

test('only complete model sets are offered and ordered',()=>{
 const files=modelFiles([...parts,...['../bad.gguf','mmproj-model.gguf','MTP/t.gguf','adapter.gguf','config.json','x-00001-of-00009.gguf'].map(p=>entry(p))]);
 assert.equal(files.length,1);
 assert.equal(files[0].count,2);
 assert.equal(files[0].path,selection.path);
 assert.equal(files[0].bytes,2*data.length);
});

test('stream to one folder, pin revision, remove owned files only',async t=>{
 const root=await sandbox(t);
 let done=0;
 const downloaded=await downloadHub(selection,root,new AbortController().signal,(_,n)=>done=n,async url=>{
  if (!url.includes('/api/')) assert.ok(url.startsWith('https://huggingface.co/'+repo+'/resolve/'+revision+'/Q4/'));
  return fetcher(url);
 });
 assert.equal(done,2*data.length);
 const receipts=hubReceipts(root);
 const args={family:'qwen',model:'IQ3_S',hubModel:'mine'};
 receipts.remember('mine',downloaded,{...args,gguf_dir:downloaded.paths[0],custom_label:'My model'});
 assert.equal(receipts.restore(args).gguf_dir,downloaded.paths[0]);
 assert.equal(receipts.restore(args).custom_label,'My model');
 assert.throws(()=>receipts.restore({...args,model:'other'}));
 assert.equal(receipts.has('mine'),true);
 const [first,second]=downloaded.paths;
 assert.deepEqual(await readFile(first),data);
 await writeFile(second,'replacement file');
 await writeFile(join(downloaded.dir,'local.txt'),'unrelated');
 assert.throws(()=>receipts.restore(args),/integrity/);
 receipts.remove('mine',()=>false);
 assert.deepEqual((await readdir(downloaded.dir)).sort(),['local.txt','x-00002-of-00002.gguf']);
 assert.equal(receipts.has('mine'),false);
});

test('cancellation, invalid redirects, changed metadata and bad hashes never leave partial files',async t=>{
 const root=await sandbox(t);
 for(const mode of ['cancel','redirect','change','hash','unsupported']){
  const abort=new AbortController();
  const get=async url=>url.includes('/api/') ? metadata() :
   mode==='redirect' ? Response.redirect('https://example.com/file') :
   new Response(mode==='hash' ? Buffer.from('GGUF corrupt') : mode==='unsupported' ? Buffer.alloc(data.length) : data);
  await assert.rejects(downloadHub({...selection,revision:mode==='change'?'b'.repeat(40):revision},root,abort.signal,
   (_,n)=>{if(mode==='cancel' && n)abort.abort();},get), /abort|Invalid|changed|integrity|supported/i);
  assert.deepEqual(await readdir(root),[]);
 }
});

test('split fine-tunes use the checked catalog selection, even with an older repository-based scan',async()=>{
 const paths=['/hf/a.gguf','/hf/b.gguf','/hf/mmproj.gguf'];
 const file={count:2,parts:[{bytes:100},{bytes:200}],projector:{name:'mmproj.gguf'}};
 const download={dir:'/hf',repo:'huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF',paths,file,name:'Qwen.gguf'};
 const files=paths.slice(0,2).map(path=>({role:'model',path,verified:'size'}));
 const signal=AbortSignal.timeout(2000);
 for(const [family,model] of [['unsloth','UD-Q4_K_XL'],['swift','IQ3_S']]){
  const catalog={families:[{family,sizes:[{model}]}]};
  const plan={file_set_status:'plausible',issues:[],candidate_selection:{family,model,custom:false,basis:'known_shard_names_only'}};
  for(const scan of [{family:family+'/repository',model:'Qwen'}, {family,model}, {family,model:'bad'}]){
   const control={scan:async()=>({builds:[{...scan,can_start:true,files}]}),
    importPlan:async path=>{assert.equal(path,paths[0]);return plan;}};
   const choice=await hubSelection(control,download,signal,catalog);
   assert.equal(choice.family,family);
   assert.equal(choice.model,model);
   assert.equal(choice.gguf_dir,paths[0]);
   assert.equal(choice.custom_label,'Huihui-Qwen3.8-Flash-Next-abliterated-v2-'+model);
   assert.equal(choice.vision,'yes');
   assert.equal(choice.loadAfter,false);
   control.importPlan=async()=>({...plan,issues:['missing_shard'],plain_issues:['Missing shard 2']});
   await assert.rejects(hubSelection(control,download,signal,catalog),/Missing shard 2/);
  }
 }
});

test('skip partial and non-catalog scan matches before selecting a complete verified build',async()=>{
 const paths=['/hf/a.gguf','/hf/b.gguf'];
 const files=paths.map(path=>({role:'model',path,verified:'yes'}));
 const good={family:'swift',model:'IQ3_S',can_start:true,files};
 const builds=[{...good,family:'bad/repo'},{...good,model:'file-stem'},{...good,model:'other',files:files.slice(1)},good];
 const catalog={families:[{family:'swift',sizes:[{model:'IQ3_S'},{model:'other'}]}]};
 const result=await hubSelection({scan:async()=>({builds})},{dir:'/hf',paths},AbortSignal.timeout(2000),catalog);
 assert.equal(result.family,'swift');
 assert.equal(result.model,'IQ3_S');
 assert.equal(result.custom_label,undefined);
});

test('use verified Qwen4 shards, support custom layouts, reject unsupported plans and never auto-load',async()=>{
 const download={dir:'/fixture',paths:['/fixture/a.gguf','/fixture/b.gguf'],name:'Q4.gguf'};
 const files=download.paths.map((path,i)=>({role:'shard'+(i+1),path,verified:'size'}));
 const control={scan:async()=>({builds:[{family:'qwen4-35b-a3b',model:'UD-IQ4_XS',can_start:true,files}]})};
 const signal=new AbortController().signal;
 const options=await hubSelection(control,download,signal);
 assert.deepEqual(options.gguf_files,{shard1:files[0].path,shard2:files[1].path});
 assert.equal(options.loadAfter,false);
 const candidate={family:'qwen',model:'IQ3_S',custom:true};
 const other={scan:async()=>({builds:[]}),importPlan:async()=>({file_set_status:'plausible',candidate_selection:candidate})};
 assert.equal((await hubSelection(other,download,signal)).custom_label,'Q4');
 candidate.launch_only=true;
 await assert.rejects(hubSelection(other,download,signal),/not supported/);
});

import {inspectHub} from '../server/hugging-face.mjs';
import {createHubTransfer} from '../server/hub-transfer.mjs';
import {setTimeout as wait} from 'node:timers/promises';
function header(arch='qwen4exp') {
 const tag=Buffer.from('general.architecture'),n=Buffer.alloc(8),field=Buffer.alloc(12);
 n.writeBigUInt64LE(BigInt(tag.length));
 field.writeUInt32LE(8);
 field.writeBigUInt64LE(BigInt(arch.length),4);
 return Buffer.concat([Buffer.from('GGUF'),n,tag,field,Buffer.from(arch),Buffer.alloc(65536)]);
}
const match={...selection,path:'custom.gguf'};
const rangeResponse=(body,start,end)=>new Response(body.subarray(start,end+1),{status:206,headers:{'Content-Range':`bytes ${start}-${end}/${body.length}`}});
const modelCatalog={families:[{family:'qwen4-35b-a3b',sizes:[{model:'UD-IQ4_XS'}]}]};
const infoFor=content=>Response.json({sha:revision,siblings:[entry(match.path,content)]});
test('preflight reads a bounded prefix, rejects incompatible headers and strips authorization on redirects',async()=>{
 for(const arch of ['llama','qwen4exp']){
  const content=header(arch);
  const {info}=await inspectHub({...match,token:'hf_example'},modelCatalog,async(url,opts)=>{
   if(url.includes('/api/')){
    assert.equal(opts.headers.Authorization,'Bearer hf_example');
    return Response.json({sha:revision,gated:'manual',siblings:[entry(match.path,content)]});
   }
   assert.equal(opts.headers.Range,'bytes=0-65535');
   if(url.startsWith('https://huggingface.co/')){
    assert.equal(opts.headers.Authorization,'Bearer hf_example');
    return Response.redirect('https://cdn-lfs.hf.co/blob');
   }
   assert.equal(opts.headers.Authorization,undefined);
   return rangeResponse(content,0,65535);
  },undefined,true);
  assert.equal(info.status,arch==='llama'?'unsupported':'likely');
 }
 await assert.rejects(searchHub(repo,async()=>Response.json({sha:revision,private:true})),/read token/);
});
test('trusted builds need no remote weight probe, and require engine support',async()=>{
 const pins=JSON.parse(await readFile(new URL('../server/hub-pins.json',import.meta.url)));
 const pin=pins.find(p=>p.model==='UD-IQ4_XS');
 const siblings=pin.parts.map(([sha256,size],i)=>({rfilename:'Model-0000'+(i+1)+'-of-00002.gguf',size,lfs:{sha256}}));
 const get=async url=>{assert.match(url,/\/api\//);return Response.json({sha:revision,siblings});};
 for(const [catalog,status] of [[modelCatalog,'verified'],[{families:[]},'unsupported']]){
  const {info}=await inspectHub({...match,path:siblings[0].rfilename},catalog,get,undefined,true);
  assert.equal(info.status,status);
  assert.ok(info.extra>0);
 }
});
async function until(predicate){
 for(let i=0;i<300;i++){if(predicate())return;await wait(10);}
 assert.fail('Timeout waiting for transfer');
}
test('pause, restart, resume at the correct byte, wait for the running model, never persist the token',async t=>{
 const root=await sandbox(t),content=header(),token='hf_privateDemo';
 let busy=true,prepared=null,offset=0;
 const request=async (url,{headers,signal})=>{
  if(url.includes('/api/'))return infoFor(content);
  if(headers.Range==='bytes=0-65535')return rangeResponse(content,0,65535);
  if(headers.Range){
   assert.equal(headers.Range,'bytes=4096-');offset++;
   return rangeResponse(content,4096,content.length-1);
  }
  return new Response(new ReadableStream({start(c){
   c.enqueue(content.subarray(0,4096));
   signal.addEventListener('abort',()=>c.error(signal.reason),{once:true});
  }}));
 };
 const make=()=>createHubTransfer({directory:root,root:()=>root,fetcher:request,emit:()=>{},catalog:()=>modelCatalog,
  control:{scan:async()=>({builds:[]}),importPlan:async()=>({candidate_selection:{family:'qwen4-35b-a3b',model:'UD-IQ4_XS',custom:true},file_set_status:'plausible'})},
  idle:()=>!busy,prepare:(d,v)=>{assert.equal(v.loadAfter,false);prepared=d.paths[0];}});
 const transfer=make();
 const {id}=transfer.start({...match,token});
 await until(()=>transfer.state().bytes===4096);
 await transfer.pause(id);
 await transfer.close();
 assert.equal((await readFile(join(root,'hub-transfer.json'),'utf8')).includes(token),false);
 const after=make();
 t.after(()=>after.close());
 assert.equal(after.state().bytes,4096);
 assert.equal(after.state().phase,'paused');
 after.start({id,token},true);
 await until(()=>after.state()?.phase==='waiting');
 assert.equal(prepared,null);
 busy=false;
 await until(()=>after.state()===null);
 assert.equal(offset,1);
 assert.deepEqual(await readFile(prepared),content);
});
test('interrupted stream retries, server ignoring Range does not duplicate bytes',async t=>{
 const root=await sandbox(t),content=header();
 let tries=0;
 const d=await downloadHub(match,root,new AbortController().signal,()=>{},async(url,opts)=>{
  if(url.includes('/api/'))return infoFor(content);
  if(++tries===1)return new Response(content.subarray(0,1000));
  assert.equal(opts.headers.Range,'bytes=1000-');
  return new Response(content);
 },{start(){}});
 assert.equal(tries,2);
 assert.deepEqual(await readFile(d.paths[0]),content);
});
test('recommendations respect reserves, space, compatibility and unknown hardware',async()=>{
 const {build}=await import('esbuild');
 const bundle=await build({entryPoints:['src/lib/hub-fit.ts'],bundle:true,write:false,platform:'node',format:'esm'});
 const {hubChoices}=await import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
 const files=['Q2','Q4','Q6'].map((name,i)=>({name,path:name,bytes:(i+1)*8*2**30,count:1}));
 const checks={Q2:{status:'likely'},Q4:{status:'verified'},Q6:{status:'unsupported'}};
 const budget={ramGb:64,vramGb:24,profile:'work',driverReserve:false};
 const recommend=overrides=>hubChoices(files,checks,[],{...budget,...overrides}).find(r=>r.recommended)?.file.name;
 const version={id:'swift-iq3',model:'IQ3_S',sourceFamily:'swift',memory_gb:12};
 const installed=[{model:version.id,ready:true}];
 for(const status of ['likely','verified']){
  const check={Q2:{status,family:'swift',model:version.model}};
  const [row]=hubChoices(files,check,[{sizes:[version]}],{...budget,installed});
  assert.equal(row.blocked,status==='verified');
 }
 assert.equal(recommend({}),'Q4');
 assert.equal(recommend({disk:10*2**30}),'Q2');
 assert.equal(recommend({ramGb:null}),undefined);
 assert.equal(recommend({ramReserve:64,gpuReserve:24000}),undefined);
 assert.equal(recommend({freeRamGb:0,freeVramGb:0}),undefined);
});

test('discard leaves unrelated files and files that replaced the partial download intact',async t=>{
 const root=await sandbox(t),content=header();
 const get=async(url,{headers})=>url.includes('/api/')?infoFor(content):headers.Range?
  rangeResponse(content,0,65535):new Response(content);
 const transfer=createHubTransfer({directory:root,root:()=>root,fetcher:get,emit:()=>{},catalog:()=>modelCatalog,
   control:{scan:async()=>({builds:[]}),importPlan:async()=>({candidate_selection:null})},
   idle:()=>false,prepare:()=>assert.fail('unsupported model')});
 const {id}=transfer.start(match);
 await until(()=>transfer.state().phase==='paused');
 const {dir}=JSON.parse(await readFile(join(root,'hub-transfer.json'),'utf8'));
 const {rename}=await import('node:fs/promises');
 await rename(join(dir,match.path),join(dir,'other.gguf'));
 await writeFile(join(dir,match.path),'user replacement');
 transfer.discard(id);
 assert.equal(transfer.state(),null);
 assert.equal(await readFile(join(dir,match.path),'utf8'),'user replacement');
 assert.deepEqual(await readFile(join(dir,'other.gguf')),content);
});
test('bad range offsets never corrupt an existing prefix',async t=>{
 const root=await sandbox(t),content=header(),dir=await mkdtemp(join(root,'hf-'));
 const prefix=content.subarray(0,32);
 await writeFile(join(dir,match.path),prefix);
 await assert.rejects(downloadHub(match,root,new AbortController().signal,()=>{},async url=>
  url.includes('/api/')?infoFor(content):rangeResponse(content,10,content.length-1),{dir,start(){}}),/integrity/);
 assert.deepEqual(await readFile(join(dir,match.path)),prefix);
});
test('pinned resume can proceed after a new main revision is published',async()=>{
 const content=header();
 const {info}=await inspectHub(match,modelCatalog,async(url,options)=>{
  if(url.includes('/revision/'+revision))return infoFor(content);
  if(url.includes('/api/'))return Response.json({sha:'b'.repeat(40),siblings:[]});
  assert.ok(url.includes('/resolve/'+revision+'/'));
  return rangeResponse(content,0,65535);
 },undefined,'resume');
 assert.equal(info.status,'likely');
});

function thinkingCap() {
 const content=header();
 const siblings=[1,2,3].map(i=>entry('ThinkingCap-Q4_K_M-0000'+i+'-of-00003.gguf',content));
 const version={id:'thinkingcap-q4_k_m',model:'Q4_K_M',polyEngine:true,polyHub:{repo,revision,siblings}};
 const catalog={families:[{family:'thinkingcap-qwen4',sizes:[version]}]};
 const args={repo,revision,path:siblings[0].rfilename};
 return {content,siblings,version,catalog,args};
}

test('Poly catalog recognition requires the exact set and an available build',async()=>{
 const {args,catalog,version,siblings,content}=thinkingCap();
 const check=async rows=>(await inspectHub(args,catalog,async url=>url.includes('/api/')?
  Response.json({sha:revision,siblings:rows}):rangeResponse(content,0,65535),undefined,true)).info;
 assert.equal((await check(siblings)).status,'verified');
 version.offered=false;
 assert.equal((await check(siblings)).status,'unsupported');
 version.offered=true;
 assert.notEqual((await check([...siblings.slice(0,2),{...siblings[2],lfs:{sha256:'f'.repeat(64)}}])).status,'verified');
 await assert.rejects(check(siblings.slice(0,2)),/changed/);
});

test('ThinkingCap keeps all three GGUFs on setup failure, rehashes offline and resumes in place',async t=>{
 const root=await sandbox(t);
 const {args,catalog,siblings,content}=thinkingCap();
 let network=0,attempts=0,dir;
 const make=()=>createHubTransfer({directory:root,root:()=>root,installRoot:()=>root,catalog:()=>catalog,emit:()=>{},idle:()=>true,
  control:{scan(){assert.fail('a verified Poly set must not use the Strata-only scanner');}},
  fetcher:async url=>{
   network++;
   return url.includes('/api/')?Response.json({sha:revision,siblings}):new Response(content);
  },
  async prepare(download,values){
   attempts++;
   assert.equal(values.family,'thinkingcap-qwen4');
   assert.equal(values.model,'Q4_K_M');
   assert.equal(values.loadAfter,false);
   assert.equal(values.gguf_dir,download.dir);
   assert.equal(download.paths.length,3);
   if(attempts===1){dir=download.dir;throw Error('setup interrupted');}
   assert.equal(download.dir,dir);
  }});
 const initial=make(),{id}=initial.start(args);
 await until(()=>initial.state()?.error==='setup interrupted');
 assert.equal(network,4);
 assert.equal(attempts,1);
 assert.equal((await readdir(join(root,'marks'))).length,3);
 const third=join(dir,siblings[2].rfilename);
 const corrupt=Buffer.from(content);
 corrupt[corrupt.length-1]^=1;
 await writeFile(third,corrupt);
 const restarted=make();
 restarted.start({id},true);
 await until(()=>restarted.state()?.error==='File integrity check failed.');
 assert.equal(attempts,1);
 assert.deepEqual(await readFile(third),corrupt);
 await writeFile(third,content);
 restarted.start({id},true);
 await until(()=>attempts===2 && !restarted.state());
 assert.equal(network,4);
 assert.deepEqual((await readdir(dir)).sort(),siblings.map(f=>f.rfilename));
 await assert.rejects(readFile(join(root,'hub-transfer.json')), {code:'ENOENT'});
});

test('a pinned projector joins the transfer, not the shard count, and resumes offline',async t=>{
 const root=await sandbox(t);
 const {args,catalog,version,siblings,content}=thinkingCap();
 const reader=header('clip');
 const projector=entry('mmproj-Qwen4-f16.gguf',reader);
 version.polyHub.projector=projector;
 version.images=true;
 const rows=[...siblings,entry('mmproj-BF16.gguf'),projector];
 const fetcher=async url=>url.includes('/api/') ? Response.json({sha:revision,siblings:rows})
   : new Response(url.endsWith(projector.rfilename)?reader:content);
 const check=await inspectHub(args,catalog,fetcher,undefined,true);
 assert.equal(check.info.projectorBytes,reader.length);
 assert.equal(check.file.count,3);
 assert.equal(check.file.bytes,3*content.length);
 let attempts=0;
 const make=offline=>createHubTransfer({directory:root,root:()=>root,installRoot:()=>root,catalog:()=>catalog,emit:()=>{},idle:()=>true,
  control:{},fetcher:offline?()=>assert.fail('unexpected refetch'):fetcher,
  async prepare(download,values){
    assert.equal(values.vision,'yes');
    assert.equal(download.paths.length,4);
    assert.deepEqual(await readFile(download.paths[3]),reader);
    if(++attempts===1)throw Error('interrupted');
  }});
 const transfer=make(false);
 const {id}=transfer.start(args);
 await until(()=>transfer.state()?.error==='interrupted');
 assert.equal(transfer.state().total,3*content.length+reader.length);
 const next=make(true);
 next.start({id},true);
 await until(()=>attempts===2 && !next.state());
});

test('do not pair a text-only build or an unrelated projector',async()=>{
 const {args,catalog,version,siblings}=thinkingCap();
 const projector=entry('mmproj-Qwen4.gguf',header('clip'));
 version.polyHub.projector=projector;
 for(const [images,row] of [[true,entry(projector.rfilename)],[false,projector],[true,{...projector,rfilename:'../mmproj.gguf'}]]) {
   version.images=images;
   const result=await inspectHub(args,catalog,async()=>Response.json({sha:revision,siblings:[...siblings,row]}),undefined,true);
   assert.equal(result.file.projector,undefined);
   assert.equal(result.info.projectorBytes,undefined);
 }
});

test('registered image builds include the exact projector in the Control scan and Qwen4 plan',async()=>{
 const pins=JSON.parse(await readFile(new URL('../server/hub-pins.json',import.meta.url)));
 const pin=pins.find(row=>row.family==='qwen4-35b-a3b' && row.projectors?.[0][2].endsWith('.gguf'));
 const siblings=pin.parts.map(([sha256,size],i)=>({rfilename:'model-0000'+(i+1)+'-of-00002.gguf',size,lfs:{sha256}}));
 const [sha256,size,name]=pin.projectors[0];
 siblings.push({rfilename:'vision/'+name,size,lfs:{sha256}});
 const catalog={families:[{family:pin.family,sizes:[{model:pin.model,images:true}]}]};
 const {file,info}=await inspectHub({...selection,path:siblings[0].rfilename},catalog,async()=>Response.json({sha:revision,siblings}),undefined,true);
 assert.equal(info.projectorBytes,size);
 const paths=['/models/a','/models/b','/models/'+name];
 const control={scan:async(dir,opts)=>{
  assert.equal(opts.pictures,true);
  return {builds:[{can_start:true,family:pin.family,model:pin.model,
   files:['shard1','shard2','mmproj'].map((role,i)=>({path:paths[i],verified:'yes',role}))}]};
 }};
 const plan=await hubSelection(control,{dir:'/models',paths,repo,file},new AbortController().signal,catalog);
 assert.equal(plan.gguf_files.mmproj,paths[2]);
 assert.equal(plan.vision,'yes');
});

test('a Flash Next mirror without a projector uses its pinned public companion',async()=>{
 const pins=JSON.parse(await readFile(new URL('../server/hub-pins.json',import.meta.url)));
 const pin=pins.find(row=>row.family==='unsloth' && row.model==='UD-IQ4_XS');
 const siblings=pin.parts.map(([sha256,size],i)=>({rfilename:'Mirror-0000'+(i+1)+'-of-00003.gguf',size,lfs:{sha256}}));
 const catalog={families:[{family:pin.family,sizes:[{model:pin.model,images:true}]}]};
 const {file,info}=await inspectHub({...selection,path:siblings[0].rfilename},catalog,
    async()=>Response.json({sha:revision,siblings}),undefined,true);
 assert.equal(info.status,'verified');
 assert.equal(info.projectorBytes,907543008);
 assert.equal(file.projector.source.repo,'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF');
 assert.match(file.projector.source.revision,/^[0-9a-f]{40}$/);
 const plan=await hubSelection({},{dir:'/models',paths:siblings.map(f=>f.rfilename),repo,file},new AbortController().signal,catalog);
 assert.equal(plan.family,pin.family);
 assert.equal(plan.vision,'yes');
});

test('a named complete Tiel GGUF with embedded MTP is distinct from its projector and MTP sidecar',()=>{
 const name='Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf';
 assert.deepEqual(modelFiles([name,'mmproj-BF16.gguf','MTP/model.gguf'].map(n=>entry(n))).map(f=>f.name),[name]);
});

test('NemoChonk on gfx1100 selects each complete pinned set in place with 32K and drafting off',async()=>{
 const {isPolyConfig,POLY_FAMILIES}=await import('../server/polystrata-bridge.mjs');
 const {polyResources}=await import('../server/poly-resources.mjs');
 const pins=JSON.parse(await readFile(new URL('../../../packaging/linux/nemochonk.json',import.meta.url)));
 const cfg={exe:'/engine-poly/maya-nemochonk',arch:'nemochonk',backend:'hip',gpu:0,args:['--model','test.gguf']};
 assert.ok(isPolyConfig(cfg));
 const hardware={gpus:[{index:0,vendor:'amd',arch:'gfx1100',reservation_driver:'slate_xtx_7900'}]};
 assert.equal(polyResources(cfg,{},hardware).env.NC_REGISTER,'0');
 assert.throws(()=>polyResources(cfg,{},{gpus:[{index:0,arch:'gfx1151'}]}),/gfx1100/);
 for(const [family,{repo,revision,builds,projector}] of Object.entries(pins)){
  assert.ok(POLY_FAMILIES.has(family));
  for(const [model,parts] of Object.entries(builds)){
   const siblings=parts.map(([rfilename,size,sha256])=>({rfilename,size,lfs:{sha256}}));
   const polyHub={repo,revision,arch:'nemochonk',siblings};
   if(projector)polyHub.projector={rfilename:projector[0],size:projector[1],lfs:{sha256:projector[2]}};
   const {markPictures}=await import('../server/native-vision.mjs');
   const catalog=markPictures({families:[{family,sizes:[{model,polyEngine:true,polyHub,images:!!projector}]}]},false);
   const {file,info}=await inspectHub({repo,revision,path:siblings[0].rfilename},catalog,
     async()=>Response.json({sha:revision,siblings:projector?[...siblings,polyHub.projector]:siblings}),undefined,true);
   assert.equal(info.status,'verified');
   assert.ok(file.parts.every(p=>p.polyVerified));
   const dir='/models/hf-abcdef';
   const paths=file.parts.map(p=>join(dir,p.path.split('/').at(-1)));
   if(projector){
    assert.equal(file.projector.hash,projector[2]);
    paths.push(join(dir,file.projector.name));
   }
   assert.deepEqual(await hubSelection({}, {repo,file,dir,paths},AbortSignal.timeout(1000),catalog),
     {family,model,context:32768,gguf_dir:dir,vision:projector?'yes':'no',drafting:projector?'auto':'off',kv:'int8',loadAfter:false});
  }
 }
});

const atomicRepo='AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF';
test('AtomicChat nested NemoChonk copies match the bundled builds only with all pinned digests',async()=>{
 const family='nemochonk-uncensored';
 const pin=JSON.parse(await readFile(new URL('../../../packaging/linux/nemochonk.json',import.meta.url)))[family];
 for(const [model,parts] of Object.entries(pin.builds)){
  const originals=parts.map(([rfilename,size,sha256])=>({rfilename,size,lfs:{sha256}}));
  const polyHub={repo:pin.repo,revision:pin.revision,arch:'nemochonk',siblings:originals};
  const catalog={families:[{family,sizes:[{model,polyEngine:true,polyHub}]}]};
  const siblings=originals.map(p=>({...p,rfilename:'NemoChonk-Nano-95B-A7B-Preview-Uncensored-'+model+'/'+p.rfilename}));
  const args={repo:atomicRepo,revision,path:siblings[0].rfilename};
  const fetcher=async url=>url.includes('/api/')?Response.json({sha:revision,siblings}):new Response(header('nemochonk').subarray(0,65536),{status:206,headers:{'Content-Range':'bytes 0-65535/'+siblings[0].size}});
  const {file,info}=await inspectHub(args,catalog,fetcher,undefined,true);
  assert.equal(info.status,'verified');
  assert.equal(info.model,model);
  assert.deepEqual(file.parts.map(p=>p.path),siblings.map(p=>p.rfilename));
  assert.deepEqual(file.parts.map(p=>p.name),originals.map(p=>p.rfilename));
  catalog.families[0].available=false;
  assert.equal((await inspectHub(args,catalog,fetcher,undefined,true)).info.status,'unsupported');
  catalog.families[0].available=true;
  siblings.at(-1).lfs={sha256:'0'.repeat(64)};
  assert.equal((await inspectHub(args,catalog,fetcher,undefined,true)).info.status,'unsupported');
 }
});

test('NemoChonk mirror downloads the selected paths and hands canonical filenames to setup',async t=>{
 const root=await sandbox(t);
 const content=[header('nemochonk'),Buffer.concat([header('nemochonk'),Buffer.of(1)])];
 const originals=content.map((bytes,i)=>entry('model-0000'+(i+1)+'-of-00002.gguf',bytes));
 const siblings=content.map((bytes,i)=>entry('folder/mirror-0000'+(i+1)+'-of-00002.gguf',bytes));
 const polyHub={repo,revision:'b'.repeat(40),arch:'nemochonk',siblings:originals};
 const catalog={families:[{family:'nemochonk-uncensored',sizes:[{model:'Q4_K_M',polyEngine:true,polyHub}]}]};
 const urls=[];
 let prepared;
 const transfer=createHubTransfer({directory:root,root:()=>root,installRoot:()=>root,catalog:()=>catalog,emit:()=>{},idle:()=>true,
  fetcher:async url=>{
   if(url.includes('/api/'))return Response.json({sha:revision,siblings});
   urls.push(url);
   return new Response(content[urls.length-1]);
  },
  async prepare(download,values){prepared={download,values};}});
 transfer.start({repo:atomicRepo,revision,path:siblings[0].rfilename});
 await until(()=>!transfer.state() || transfer.state().error);
 assert.equal(transfer.state(),null);
 assert.deepEqual(urls,siblings.map(p=>'https://huggingface.co/'+atomicRepo+'/resolve/'+revision+'/'+p.rfilename));
 const {download,values}=prepared;
 assert.equal(values.family,'nemochonk-uncensored');
 assert.equal(values.context,32768);
 assert.deepEqual(download.paths,originals.map(p=>join(values.gguf_dir,p.rfilename)));
 assert.deepEqual(await Promise.all(download.paths.map(p=>readFile(p))),content);
});

test('AtomicChat Preview and other NemoChonk conversions use the AMD custom build flow',async t=>{
 const root=await sandbox(t);
 const source='AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF';
 const family={family:'nemochonk',feed:true,sizes:[{model:'Q3_K_M',polyEngine:true}]};
 const catalog={families:[family]};
 const bytes=header('nemochonk');
 const name='NemoChonk-Nano-95B-A7B-Preview-IQ2_M';
 const row=entry(name+'/'+name+'.gguf',bytes);
 const args={repo:source,revision,path:row.rfilename};
 const fetcher=async(url,opts)=>url.includes('/api/')?Response.json({sha:revision,siblings:[row]}):
  opts.headers.Range?rangeResponse(bytes,0,65535):new Response(bytes);
 const inspect=async c=>(await inspectHub(args,c,fetcher,undefined,true)).info;
 assert.equal((await inspect({families:[]})).status,'unsupported');
 assert.equal((await inspect(catalog)).status,'likely');
 let options;
 const transfer=createHubTransfer({directory:root,root:()=>root,catalog:()=>catalog,emit:()=>{},idle:()=>true,
  fetcher,async prepare(download,values){options=values;}});
 transfer.start(args);
 await until(()=>!transfer.state() || transfer.state().error);
 assert.equal(transfer.state(),null);
 assert.equal(options.family,'nemochonk');
 assert.equal(options.custom_label,name);
 assert.match(options.model,/^hf-[0-9a-f]{16}$/);
 assert.equal(options.context,32768);
 assert.deepEqual(await readFile(join(options.gguf_dir,name+'.gguf')),bytes);
 row.lfs.sha256='0'.repeat(64);
 options=null;
 transfer.start(args);
 await until(()=>transfer.state()?.error);
 assert.equal(transfer.state().error,'File integrity check failed.');
 assert.equal(options,null);
});

test('Hub downloads queue additional models sequentially without blocking or leaking tokens',async t=>{
 const root=await sandbox(t);
 const family={family:'muse-glimmer',feed:true,sizes:[{model:'Q4_K_M',polyEngine:true}]};
 const catalog={families:[family]};
 const bytesA=header('muse-glimmer');
 const bytesB=Buffer.concat([header('muse-glimmer'),Buffer.from('extra-b')]);
 const bytesC=Buffer.concat([header('muse-glimmer'),Buffer.from('extra-c')]);
 const rowA=entry('Muse-Glimmer-1.5-30B-Uncensored-IQ3_XS.gguf',bytesA);
 const rowB=entry('Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf',bytesB);
 const rowC=entry('Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf',bytesC);
 const siblings=[rowA,rowB,rowC];
 const byPath=new Map([[rowA.rfilename,bytesA],[rowB.rfilename,bytesB],[rowC.rfilename,bytesC]]);
 let releaseFirst;
 const gate=new Promise(resolve=>{releaseFirst=resolve;});
 const fetcher=async(url,opts)=>{
  if(url.includes('/api/'))return Response.json({sha:revision,siblings});
  const name=decodeURIComponent(url.split('/').pop());
  const data=byPath.get(name);
  if(opts.headers.Range)return rangeResponse(data,0,Math.min(65535,data.length-1));
  if(name===rowA.rfilename)await gate;
  return new Response(data);
 };
 const prepared=[];
 const transfer=createHubTransfer({directory:root,root:()=>root,catalog:()=>catalog,emit:()=>{},idle:()=>true,
  fetcher,async prepare(_download,values){prepared.push(values.custom_label);}});
 const reqA={repo:'Abiray/Muse-Glimmer-1.5-30B-Uncensored-GGUF',revision,path:rowA.rfilename};
 const reqB={repo:'Abiray/Muse-Glimmer-1.5-30B-Uncensored-GGUF',revision,path:rowB.rfilename,token:'hf_secret_queue_token'};
 const reqC={repo:'Abiray/Muse-Glimmer-1.5-30B-Uncensored-GGUF',revision,path:rowC.rfilename};

 transfer.start(reqA);
 transfer.start(reqB);
 transfer.start(reqB); // duplicate enqueue is ignored
 transfer.start(reqC);

 const st=transfer.state();
 assert.equal(st.path,rowA.rfilename);
 assert.deepEqual(st.queue.map(q=>q.path),[rowB.rfilename,rowC.rfilename]);
 const savedQueue=await readFile(join(root,'hub-transfer-queue.json'),'utf8');
 assert.equal(savedQueue.includes('hf_secret_queue_token'),false);

 // Remove B before A finishes; C should automatically download next
 transfer.dequeue(st.queue[0].id);
 assert.deepEqual(transfer.state().queue.map(q=>q.path),[rowC.rfilename]);

 releaseFirst();
 await until(()=>!transfer.state() && prepared.length===2);
 assert.deepEqual(prepared,['Muse-Glimmer-1.5-30B-Uncensored-IQ3_XS','Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M']);
 await assert.rejects(readFile(join(root,'hub-transfer-queue.json')),{code:'ENOENT'});
});
