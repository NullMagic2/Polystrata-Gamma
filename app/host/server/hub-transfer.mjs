import {randomUUID} from 'node:crypto';
import {openSync, closeSync, readFileSync, writeFileSync, renameSync, unlinkSync, realpathSync, lstatSync, rmdirSync} from 'node:fs';
import {basename, dirname, join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {completedPolyTransfer,inspectHub, downloadHub, hubSelection} from './hugging-face.mjs';

// One transfer runs at a time; additional requests queue sequentially. Network and file I/O never take the engine lock.
// A restart leaves a paused transfer and pending queue, with no bearer token on disk.
export function createHubTransfer({directory,root,installRoot,control,catalog,installed=()=>[],fetcher=fetch,emit,idle,prepare}) {
  const journal=join(directory,'hub-transfer.json');
  const queueJournal=join(directory,'hub-transfer-queue.json');
  let preparing=false,closing=false,record=null, task=null, abort=null, phase='paused', error='', bytes=0, file='';
  /** @type {Array<{id:string,repo:string,path:string,revision:string,restricted:boolean,token?:string}>} */
  let queue=[];
  try {
    const saved=JSON.parse(readFileSync(journal,'utf8'));
    if(saved.dir && Array.isArray(saved.parts)){
      record=saved;
      if(validFolder())bytes=saved.parts.reduce((n,name)=>{
        try {const st=lstatSync(join(saved.dir,name));return n+(st.isFile()?st.size:0);}catch{return n;}
      },0);
    }
  } catch { /* No pending transfer. */ }
  try {
    const savedQueue=JSON.parse(readFileSync(queueJournal,'utf8'));
    if(Array.isArray(savedQueue)){
      queue=savedQueue.filter(q=>q && typeof q.id==='string' && typeof q.repo==='string' && typeof q.path==='string' && /^[a-f0-9]{40}$/i.test(q.revision))
        .map(({id,repo,path,revision,restricted})=>({id,repo,path,revision,restricted:!!restricted}));
    }
  } catch { /* No pending queue. */ }
  function saveQueue(){
    if(!queue.length){
      try {unlinkSync(queueJournal);}catch(e){if(e.code!=='ENOENT')throw e;}
      return;
    }
    const clean=queue.map(({id,repo,path,revision,restricted})=>({id,repo,path,revision,restricted:!!restricted}));
    writeFileSync(queueJournal+'.tmp',JSON.stringify(clean),{mode:0o600});
    renameSync(queueJournal+'.tmp',queueJournal);
  }
  function publicQueue(){
    return queue.map(({id,repo,path,revision,restricted})=>({id,repo,path,revision,restricted:!!restricted}));
  }
  function validFolder(){
    return record && /^hf-[\w-]{6}$/.test(basename(record.dir)) &&
      record.parts.every(name=>name===basename(name) && /\.(gguf|strata)$/i.test(name)) &&
      realpathSync(record.dir)===record.dir && realpathSync(root())===dirname(record.dir);
  }
  function identity(path){
    const st=lstatSync(path,{bigint:true});
    return st.isFile() && st.nlink===1n ? String(st.dev)+':'+String(st.ino)+':'+String(st.birthtimeNs) : null;
  }
  function state(){
    if(!record || preparing)return null;
    const {id,repo,path,total,restricted}=record;
    return {id,repo,path,phase,error,bytes,total,file,restricted,queue:publicQueue()};
  }
  function clear() {
    try {unlinkSync(journal);}catch(e){if(e.code!=='ENOENT')throw e;}
    record=null; bytes=0;file='';error='';
  }
  function drainQueue(){
    if(closing || task || record || preparing || !queue.length)return;
    const next=queue.shift();
    saveQueue();
    start(next,false);
  }
  function dequeue(id){
    const before=queue.length;
    queue=queue.filter(item=>item.id!==id);
    if(queue.length!==before){saveQueue();emit();}
  }
  function discard(id){
    if(task || !record || record.id!==id)throw new Error('Pause the download first.');
    if(record.dir) {
      try {
        if(!validFolder())throw new Error('Choose the original model folder.');
        for(const name of record.parts) {
          const path=join(record.dir,name);
          try {if(record.identities?.[name] && identity(path)===record.identities[name])unlinkSync(path);}catch(e){if(e.code!=='ENOENT')throw e;}
        }
        try {rmdirSync(record.dir);}catch(e){if(e.code!=='ENOTEMPTY')throw e;}
      }catch(e){if(e.code!=='ENOENT')throw e;}
    }
    clear();
    if(queue.length && !closing)drainQueue();
    else emit();
  }
  function start(args,resume=false){
    if(resume){
      if(task || !record || args.id!==record.id)throw new Error('Finish or discard the current download first.');
      if(record.dir && !validFolder())throw new Error('Choose the original model folder.');
    } else {
      const {repo,path,revision}=args;
      if(typeof repo!=='string' || typeof path!=='string' || !/^[a-f0-9]{40}$/i.test(revision))throw new Error('Invalid Hugging Face repository or file.');
      if(task || record || preparing){
        const same=x=>x && x.repo===repo && x.path===path && x.revision===revision;
        if(!same(record) && !queue.some(same)){
          queue.push({id:randomUUID(),repo,path,revision,restricted:!!args.token,token:args.token});
          saveQueue();
          emit();
        }
        return state();
      }
    }
    const {repo,path,revision}=resume?record:args;
    if(typeof repo!=='string' || typeof path!=='string' || !/^[a-f0-9]{40}$/i.test(revision))throw new Error('Invalid Hugging Face repository or file.');
    if(!resume)record={id:args.id || randomUUID(),repo,path,revision,restricted:!!args.token || !!args.restricted,total:0};
    abort=new AbortController();
    phase='checking';error='';
    task=run({repo,path,revision,token:args.token},abort.signal)
      .catch(e=>{
        phase='paused';
        if(!abort.signal.aborted)error=e instanceof TypeError || e.name==='TimeoutError'?'Hugging Face download failed.':e.message;
      }).finally(()=>{
        task=null;abort=null;
        if(!record && !preparing && !closing && queue.length)drainQueue();
        else emit();
      });
    emit();
    return state();
  }
  async function run(args,signal) {
    const {info,file:checked,restricted}=completedPolyTransfer(record,catalog()) ??
      await inspectHub(args,catalog(),fetcher,signal,record.dir?'resume':true);
    record.restricted=restricted;
    if(['unsupported','companion'].includes(info.status))throw new Error('This model is not supported by the installed engine.');
    if(info.status==='verified' && info.model) {
      const version=catalog()?.families?.find(f=>f.family===info.family)?.sizes.find(s=>s.model===info.model);
      if(version && installed().some(m=>m.ready && m.model===version.id))throw new Error('This model is already installed.');
    }
    let last=0;
    const download=await downloadHub(args,root(),signal,(name,done,total)=>{
      bytes=done;file=name;phase='downloading';
      if(Date.now()-last>350 || done===total){last=Date.now();emit();}
    },fetcher,{
      dir:record.dir,extra:info.extra,checked,
      marks:installRoot ? join(installRoot(),'marks') : null,
      start(dir,set){
        const parts=set.parts.map(p=>p.name ?? basename(p.path));
        const identities=record.identities??{};
        if(record.dir && record.parts.some((name,i)=>name!==parts[i]))throw new Error('File integrity check failed.');
        for(const name of parts){
          const path=join(dir,name);
          if(!record.dir || (name===set.projector?.name && !record.parts.includes(name))){
            closeSync(openSync(path,'wx',0o600));
            identities[name]=identity(path);
          }
          if(!identities[name] || identity(path)!==identities[name])throw new Error('File integrity check failed.');
        }
        record={...record,dir,total:set.bytes,parts,identities};
        writeFileSync(journal+'.tmp',JSON.stringify(record),{mode:0o600});
        renameSync(journal+'.tmp',journal);
      }
    });
    args.token=undefined;
    phase='checking';emit();
    const values=await hubSelection(control,download,signal,catalog());
    signal.throwIfAborted();
    while(!idle()){
      if(phase!=='waiting'){phase='waiting';emit();}
      await delay(1000,undefined,{signal});
    }
    signal.throwIfAborted();
    // Only retire the journal after setup has saved a receipt. While the
    // install job owns progress, the user cannot discard files under it.
    preparing=true;
    try {
      await prepare(download,values);
      clear();
    } finally {preparing=false;}
  }
  async function pause(id){
    if(!record || id!==record.id)throw new Error('This operation is no longer running.');
    abort?.abort();
    await task;
  }
  return {state,start,pause,discard,dequeue,close:async()=>{closing=true;abort?.abort();await task;}};
}
