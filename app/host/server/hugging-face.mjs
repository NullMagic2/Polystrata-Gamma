/** Hub repository access. A renderer can select a published file, never a URL or a local path. */
import { createHash } from 'node:crypto';
import { constants, lstatSync, realpathSync, readFileSync, writeFileSync, unlinkSync, rmdirSync } from 'node:fs';
import { mkdir, mkdtemp, open, lstat, realpath, statfs, unlink, rmdir } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { customLabel } from './local-models.mjs';

const hub = 'https://huggingface.co';
const repoId = /^[a-z\d][\w.-]{0,95}\/[a-z\d][\w.-]{0,95}$/i;
const revision = /^[a-f0-9]{40}$/i;
const safeRepo = id => typeof id === 'string' && repoId.test(id) && !id.includes('..');
const incompatible = 'This model is not supported by the installed engine.';
function check(value, message = 'Invalid Hugging Face repository or file.') {
  if (!value) throw new Error(message);
}

async function metadata(path, fetcher, signal, token) {
  const res = await fetcher(hub + '/api/models' + path, {
    redirect: 'error', headers:headers(token), signal: AbortSignal.any([AbortSignal.timeout(25000), ...(signal ? [signal] : [])])
  });
  check(![401,403].includes(res.status), accessError);
  check(res.ok, 'Could not read the public Hugging Face repository.');
  const chunks = [];
  let bytes = 0;
  for await (const chunk of res.body) {
    check((bytes += chunk.length) <= 16 * 1024 ** 2);
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks));
}

export async function searchHub(query, fetcher = fetch, token) {
  check(typeof query === 'string' && query.trim() && query.length <= 512);
  const text = query.trim();
  const link = /^https:\/\/huggingface\.co\/([^/]+\/[^/?#]+)(?:\/(?:tree|blob|resolve)\/main(?:\/.*)?|\/)?$/i.exec(text);
  const repo = link?.[1] ?? text;
  if (safeRepo(repo)) return { repo, ...await hubFiles(repo, fetcher, undefined, token) };
  check(!text.includes('/') && !text.includes(':'));
  const results = await metadata('?' + new URLSearchParams({search:text, filter:'gguf', limit:'40', sort:'downloads', direction:'-1'}), fetcher, undefined, token);
  return { results: results.filter(m => safeRepo(m.id) && (token || !m.private && !m.gated)).map(m => ({id:m.id, downloads:Number(m.downloads) || 0})) };
}

const safePath = path => typeof path==='string' &&
  path.split('/').every(s => /^[\p{L}\p{N}_][\p{L}\p{N}_.+() -]{0,240}$/u.test(s));

// A projector is a separate download, never another language-model shard.
// Match the reader by digest and length, even if a mirror renamed the file.
function projectorFiles(rows) {
  return (rows ?? []).flatMap(row=>{
    const path=row.rfilename, bytes=row.size ?? row.lfs?.size, hash=row.lfs?.sha256;
    if (!safePath(path) || !/\.(gguf|strata)$/i.test(path) ||
        !/(?:^|[-_. /])(?:mmproj\w*|vision|projector)(?:$|[-_. /])/i.test(path) ||
        !Number.isSafeInteger(bytes) || bytes<=0 || !/^[a-f0-9]{64}$/i.test(hash)) return [];
    return [{path,bytes,hash:hash.toLowerCase()}];
  });
}

function withProjector(listing,file,info,expected) {
  if (!['verified','likely'].includes(info.status)) return {file,info,restricted:listing.restricted};
  const matches=new Map();
  for (const [sha,size,name,source] of expected ?? []) {
    let part=listing.projectors?.find(p=>p.hash===sha && p.bytes===size);
    if (!part && info.status==='verified' && source && safeRepo(source.repo) &&
        revision.test(source.revision) && safePath(source.path)) {
      part={path:source.path,hash:sha,bytes:size,source};
    }
    if (part && safePath(name) && basename(name)===name && !file.parts.some(p=>basename(p.path)===name))
      matches.set(sha,{...part,name});
  }
  if (matches.size===1) {
    const [projector]=matches.values();
    file={...file,projector};
    info={...info,projectorBytes:projector.bytes};
  }
  return {file,info,restricted:listing.restricted};
}
function transferSet(file) {
  return file.projector ? {...file,parts:[...file.parts,file.projector],bytes:file.bytes+file.projector.bytes} : file;
}
const localName = part=>part.name ?? basename(part.path);

// Present one choice per complete set. Auxiliary weights cannot be installed as a model.
export function modelFiles(siblings) {
  return groupedModelFiles(siblings, true);
}

// Studio's installed snapshots have no Hub API response. Check the local
// shard headers on selection, and keep hashes mandatory for every download.
export function groupedModelFiles(siblings, requireHash) {
  const groups = new Map();
  for (const row of siblings ?? []) {
    const path = row.rfilename;
    // Some full Tiel builds name the embedded MTP layer before the quant.
    const isAuxMtp = /(?:^|[-_. /])mtp(?:$|[-_. /])/i.test(path) &&
      !/^Tiel-Coder-35B-A3B-MTP-UD-I?Q[0-9_]+[A-Z_]*\.gguf$/i.test(path);
    if (typeof path !== 'string' || !/\.(gguf|strata)$/i.test(path) ||
        !safePath(path) || isAuxMtp ||
        /(?:^|[-_. /])(?:mmproj\w*|dflash2?|draft(?:er)?|lora|adapter|imatrix|projector|vision|tokenizer|vocab|clip|embedding|ple|loop)(?:$|[-_. /])/i.test(path)) continue;
    const match = /-(\d{5})-of-(\d{5})\.gguf$/i.exec(path);
    const count = match ? Number(match[2]) : 1, index = match ? Number(match[1]) : 1;
    if (index < 1 || index > count || count > 1024) continue;
    const key = match ? 'split:'+path.slice(0,-match[0].length)+':'+count : path;
    if (!groups.has(key)) groups.set(key, {name:match ? path.slice(0,-match[0].length)+'.gguf' : path, count, parts:[]});
    groups.get(key).parts.push({path, index, bytes:row.size ?? row.lfs?.size, hash:row.lfs?.sha256});
  }
  const files = [];
  for (const {name, count, parts} of groups.values()) {
    parts.sort((a,b) => a.index-b.index);
    const bytes = parts.reduce((sum,p) => sum + p.bytes, 0);
    if (parts.length !== count || !Number.isSafeInteger(bytes) || !parts.every((p,i) =>
      p.index === i+1 && Number.isSafeInteger(p.bytes) && p.bytes > 0 && (!requireHash || /^[0-9a-f]{64}$/i.test(p.hash)))) continue;
    files.push({name, path:parts[0].path, bytes, count, parts});
  }
  return files.sort((a,b) => a.bytes-b.bytes);
}

function headers(token) {
  if (!token) return {};
  check(typeof token==='string' && /^hf_[a-zA-Z0-9_-]{5,250}$/.test(token), accessError);
  return {Authorization:'Bearer '+token};
}
const accessError = 'Check your Hugging Face read token and repository access.';
const downloadError = 'Hugging Face download failed.';
const integrity = 'File integrity check failed.';
const changed = 'The repository changed. Search again.';
const pins = JSON.parse(readFileSync(new URL('./hub-pins.json',import.meta.url),'utf8'));
const pinFor=file=>pins.find(row=>row.parts.length===file.count &&
  row.parts.every(([hash,size],i)=>file.parts[i].hash===hash && file.parts[i].bytes===size));
const metadataCache = new Map();
const cacheKey = (repo,token) => repo+'@'+createHash('sha256').update(token || '').digest('hex');

export async function hubFiles(repo, fetcher = fetch, signal, token) {
  check(safeRepo(repo));
  const data = await metadata('/' + repo + '?blobs=true', fetcher, signal, token);
  check(typeof data.sha === 'string' && revision.test(data.sha));
  check(!data.private && !data.gated || token, accessError);
  const listing={revision:data.sha, files:modelFiles(data.siblings),projectors:projectorFiles(data.siblings),restricted:!!(data.private || data.gated)};
  // Short-lived, scoped to the credential digest. Do not retain credentials.
  if (metadataCache.size >= 12) metadataCache.delete(metadataCache.keys().next().value);
  metadataCache.set(cacheKey(repo,token),{listing,expires:Date.now()+180000});
  return listing;
}

function remote(repo,sha,part) {
  return hub+'/'+repo+'/resolve/'+sha+'/'+part.path.split('/').map(encodeURIComponent).join('/');
}

async function requestFile(url, fetcher, signal, token, range) {
  for (let i=0; i<6; i++) {
    const auth = new URL(url).origin === hub ? headers(token) : {};
    const response = await fetcher(url,{redirect:'manual',signal,
      headers:{'accept-encoding':'identity',...auth,...(range?{Range:range}:{})}});
    if ([200,206].includes(response.status)) return response;
    await response.body?.cancel();
    if ([401,403].includes(response.status)) throw new Error(accessError);
    if ([408,429,500,502,503,504].includes(response.status)) throw new Retryable(downloadError);
    const next = response.headers.get('location');
    check(response.status>=300 && response.status<400 && next,downloadError);
    const dest=new URL(next,url);
    check(dest.protocol==='https:' && !dest.port && !dest.username && !dest.password &&
      /(^|\.)(huggingface\.co|hf\.co)$/.test(dest.hostname));
    url=dest.href;
  }
  throw new Error(downloadError);
}

const archFamilies = {
  nemochonk:['nemochonk'],
  'muse-glimmer':['muse-glimmer'], muse_glimmer:['muse-glimmer'],
  qwen4exp:['qwen4-35b-a3b','qwen','unsloth','swift','gyro','coder'],
  qwen35moe:['qwen36','ornith'], inkling2:['inkling-2-mini'], inkling2_loop:['inkling-2-mini'],
  hy_v4_flash:['hy4-flash'], qwen3vl_moe:[], qwen3moe:[], bailing_moe_v3:['ling-3.2-air']
};
export function checkHeader(head) {
  check(head.subarray(0,4).equals(Buffer.from('GGUF')), incompatible);
  const tag = Buffer.from('general.architecture'), pos = head.indexOf(tag);
  if (pos < 8 || head.readBigUInt64LE(pos-8) !== BigInt(tag.length)) return;
  const type = pos + tag.length;
  if (type+12 > head.length || head.readUInt32LE(type) !== 8) return;
  const len = Number(head.readBigUInt64LE(type+4));
  if (len > 0 && type+12+len <= head.length) {
    const arch=head.toString('utf8',type+12,type+12+len);
    check(Object.hasOwn(archFamilies,arch),incompatible);
    return arch;
  }
}

async function probe(repo,sha,part,token,fetcher,signal) {
  const count=Math.min(65536,part.bytes);
  const response=await requestFile(remote(repo,sha,part),fetcher,signal,token,'bytes=0-'+(count-1));
  if (response.status===206 && response.headers.get('content-range')!==`bytes 0-${count-1}/${part.bytes}`) {
    await response.body.cancel();
    throw new Error(changed);
  }
  // Stop reading even if a CDN ignored the Range header.
  const buffer=Buffer.alloc(count);
  let filled=0;
  for await (const chunk of response.body) {
    const n=Math.min(chunk.length,count-filled);
    buffer.set(chunk.subarray(0,n),filled);filled+=n;
    if(filled===count)break;
  }
  check(filled===count,downloadError);
  return buffer;
}

// The Poly bridge gets these manifests from the installer's own catalog.
// Never promote a filename, header, or size-only match to a trusted build.
function polyMatch(catalog, repo, path, file) {
  for (const family of catalog?.families ?? []) {
    for (const version of family.sizes ?? []) {
      const source=version.polyHub;
      if (!version.polyEngine || !source) continue;
      // NemoChonk mirrors may rename or nest the same weights. Without a
      // Hub listing (offline resume), require the original repo and path.
      const byDigest=source.arch==='nemochonk' && !!file;
      if (!byDigest && source.repo.toLowerCase()!==repo.toLowerCase()) continue;
      const [expected]=modelFiles(source.siblings);
      if (!expected || expected.count!==source.siblings.length || (byDigest ? file.path : expected.path)!==path) continue;
      if (file && (file.count!==expected.count || file.parts.length!==expected.count || !expected.parts.every((p,i)=>
        (byDigest || p.path===file.parts[i].path) && p.bytes===file.parts[i].bytes && p.hash===file.parts[i].hash.toLowerCase()))) continue;
      if (byDigest) {
        // Fetch from the selected revision, but install under the names required by the engine.
        expected.path=file.path;
        expected.name=file.name;
        expected.parts.forEach((p,i)=>{
          p.name=basename(p.path);
          p.path=file.parts[i].path;
        });
      }
      // Exact digest verification also covers Poly architectures outside Control's probe list.
      for (const p of expected.parts) p.polyVerified=true;
      const status=family.available===false || version.needsNewerEngine || version.offered===false ? 'unsupported':'verified';
      const [reader]=source.projector ? projectorFiles([source.projector]) : [];
      const projectors=reader && version.imagesCapable!==false && version.images!==false ?
        [[reader.hash,reader.bytes,basename(reader.path)]] : [];
      return {file:expected,projectors,revision:source.revision,info:{status,family:family.family,model:version.model,extra:0,arch:source.arch}};
    }
  }
}

// An interrupted handoff can finish offline. The journal supplies no trusted
// digests. receive() checks the file identity and the bundled digest.
export function completedPolyTransfer(record,catalog) {
  if (!record.dir || record.restricted) return;
  const match=polyMatch(catalog,record.repo,record.path);
  if (!match || record.revision!==match.revision) return;
  const offline={restricted:false,projectors:match.projectors.map(([hash,bytes,path])=>({hash,bytes,path}))};
  const result=withProjector(offline,match.file,match.info,match.projectors);
  const {parts}=transferSet(result.file);
  if (record.parts.length===parts.length && parts.every((p,i)=>record.parts[i]===localName(p) &&
      lstatSync(join(record.dir,localName(p)),{throwIfNoEntry:false})?.size===p.bytes)) return result;
}

export async function inspectHub(args, catalog, fetcher=fetch, signal=AbortSignal.timeout(18000), fresh=false) {
  const {repo,revision:sha,path,token}=args;
  check(safeRepo(repo) && typeof sha==='string' && revision.test(sha));
  headers(token);
  const cached=metadataCache.get(cacheKey(repo,token));
  let listing=!fresh && cached?.expires>Date.now() ? cached.listing : await hubFiles(repo,fetcher,signal,token);
  if(listing.revision!==sha && (fresh==='resume' || polyMatch(catalog,repo,path)?.revision===sha)){
    const pinned=await metadata('/'+repo+'/revision/'+sha+'?blobs=true',fetcher,signal,token);
    listing={revision:pinned.sha,files:modelFiles(pinned.siblings),projectors:projectorFiles(pinned.siblings),restricted:!!(pinned.private || pinned.gated)};
  }
  const file=listing.files.find(f=>f.path===path);
  check(file && sha===listing.revision,changed);
  const poly=polyMatch(catalog,repo,path,file);
  if (poly) return withProjector(listing,poly.file,poly.info,poly.projectors);
  const pin=pinFor(file);
  const layout=pins.find(row=>row.parts.length===file.count && row.parts.every(([,size],i)=>file.parts[i].bytes===size));
  const available=(catalog?.families??[]).filter(f=>f.available!==false && f.sizes?.length);
  let status='unknown',family,model,extra=0,arch;
  if(pin) {
    ({family,model,extra}=pin);
    const version=available.find(f=>f.family===family)?.sizes.find(v=>v.model===model);
    status=pin.companion?'companion':!catalog?'verified':
      version && !version.needsNewerEngine && version.qwen4?.engine_exists!==false &&
      version.ling32?.engine_exists!==false && version.offered!==false ? 'verified':'unsupported';
  } else {
    try {
      const prefix=await probe(repo,sha,file.parts[0],token,fetcher,AbortSignal.any([signal,AbortSignal.timeout(18000)]));
      if (/\.gguf$/i.test(path)) {
        arch=checkHeader(prefix);
        if (arch) {
          const candidates=archFamilies[arch];
          family=candidates.find(id=>available.some(f=>f.family===id));
          const polyEngineReady=!catalog || available.some(f=>f.sizes?.some(s=>s.polyEngine));
          if ((arch==='muse-glimmer' || arch==='muse_glimmer') && !family && polyEngineReady) family='muse-glimmer';
          status=family || !catalog ? 'likely' : candidates.length ? 'unsupported' : 'unknown';
          if (layout && candidates.includes(layout.family)) {
            ({family,model,extra}=layout);
            const v=available.find(f=>f.family===family)?.sizes.find(s=>s.model===model);
            if(catalog && (!v || v.needsNewerEngine || v.qwen4?.engine_exists===false))status='unsupported';
          }
          if (arch==='hy_v4_flash' || file.count>128) status='unsupported';
        }
      } else if(prefix.toString('utf8',0,6)!=='STRATA') status='unsupported';
    } catch(e) {
      if(e.message===incompatible)status='unsupported';
      else throw e;
    }
  }
  // A matching architecture can use the custom-build route. Only the
  // catalog matches above are verified builds. Do not mutate cached listings.
  if (arch==='nemochonk') {
    if (!family) status='unsupported';
    return {file:{...file,arch}, info:{status,family,arch,extra:0}, restricted:listing.restricted};
  }
  if (arch==='muse-glimmer' || arch==='muse_glimmer') {
    if (!family) status='unsupported';
    return {file:{...file,arch:'muse-glimmer'}, info:{status,family,arch:'muse-glimmer',extra:0}, restricted:listing.restricted};
  }
  const version=available.find(f=>f.family===family)?.sizes.find(v=>v.model===model);
  const compatible=pin ? [pin] : pins.filter(row=>row.family===family && (!model || row.model===model));
  const readers=version?.images===false ? [] : compatible.flatMap(row=>row.projectors??[])
    .filter(([, ,name])=>name.split('.').pop().toLowerCase()===path.split('.').pop().toLowerCase());
  return withProjector(listing,file,{status,family,model,extra,arch},readers);
}

class Retryable extends Error {}
const canRetry = e=>e instanceof Retryable || e instanceof TypeError || e?.code==='ECONNRESET' || e?.code==='ERR_STREAM_PREMATURE_CLOSE' || e?.name==='TimeoutError';
const statPart = async path=>{
  try {
    const st=await lstat(path);
    check(st.isFile() && st.nlink===1,integrity);
    return st.size;
  } catch(e) {if(e.code==='ENOENT')return 0;throw e;}
};

// Recover the verified prefix hash without mapping weights or duplicating the file.
// Match setup.py's per-user _kept_mark. Changing a file invalidates its
// verification even if a replacement preserved its size and modification time.
function verificationMark(marks,path,st) {
  const key=[path,st.size,st.mtimeNs,st.dev,st.ino,st.ctimeNs].join('|');
  return join(marks,createHash('sha256').update(key).digest('hex')+'.done');
}

async function receive(part,path,url,token,fetcher,signal,progress,marks) {
  const complete=(await statPart(path))===part.bytes;
  const out=await open(path,(complete?constants.O_RDONLY:constants.O_RDWR|constants.O_CREAT)|constants.O_NOFOLLOW,0o600);
  try {
    const st=await out.stat();
    check(st.isFile() && st.nlink===1 && (complete ? st.size===part.bytes : st.size<=part.bytes),integrity);
    const verified='sha256 '+part.hash.toLowerCase();
    const prior=marks && complete && verificationMark(marks,path,await out.stat({bigint:true}));
    if (prior) {
      try { if (readFileSync(prior,'utf8')===verified) return; }
      catch { /* Missing marks are a cache miss. */ }
    }
    let offset=st.size,hash=createHash('sha256');
    if(offset) {
      for await(const chunk of out.createReadStream({autoClose:false,start:0,end:offset-1,highWaterMark:1024*1024})){
        signal.throwIfAborted();
        hash.update(chunk);
      }
    }
    if(offset<part.bytes) {
      const timeout=new AbortController(), combined=AbortSignal.any([signal,timeout.signal]);
      const timer=setTimeout(()=>timeout.abort(new DOMException('Timeout','TimeoutError')),90000);
      try {
        const response=await requestFile(url,fetcher,combined,token,offset?'bytes='+offset+'-':null);
        if(response.status===206) {
          if(response.headers.get('content-range')!==`bytes ${offset}-${part.bytes-1}/${part.bytes}`){
            await response.body.cancel();
            throw new Error(integrity);
          }
        } else if(offset) {
          // A server that ignores Range sent the full file. Never append a 200 response.
          await out.truncate(0);
          hash=createHash('sha256');offset=0;
        }
        let header=offset===0 && part.index===1 && /\.gguf$/i.test(path)?Buffer.alloc(0):null;
        for await(const chunk of response.body) {
          combined.throwIfAborted();
          timer.refresh();
          check(offset+chunk.length<=part.bytes,integrity);
          if(header) {
            header=Buffer.concat([header,chunk.subarray(0,65536-header.length)]);
            if(header.length===65536 || offset+chunk.length===part.bytes){
              if (part.polyVerified) check(header.toString('ascii',0,4)==='GGUF',incompatible);
              else checkHeader(header);
              header=null;
            }
          }
          for(let i=0;i<chunk.length;){
            const {bytesWritten}=await out.write(chunk,i,chunk.length-i,offset+i);
            check(bytesWritten>0,downloadError);
            i+=bytesWritten;
          }
          hash.update(chunk);offset+=chunk.length;progress(offset);
        }
        if(offset!==part.bytes)throw new Retryable(downloadError);
      } finally {clearTimeout(timer);}
    }
    if(hash.digest('hex')!==part.hash.toLowerCase()) {
      if (!complete) await out.truncate(0);
      throw new Error(integrity);
    }
    if (marks) {
      const end=await out.stat({bigint:true});
      const mark=verificationMark(marks,path,end);
      check(end.size===BigInt(part.bytes) && (!prior || prior===mark) &&
        mark===verificationMark(marks,path,await lstat(path,{bigint:true})),integrity);
      try {
        await mkdir(marks,{recursive:true,mode:0o700});
        writeFileSync(mark,verified,{flag:'wx',mode:0o600});
      } catch { /* Setup can independently verify if caching is unavailable. */ }
    }
  } finally {await out.close();}
}

export async function downloadHub(args, root, signal, progress, fetcher=fetch, saved=null) {
  const {repo,path,revision:sha,token}=args;
  let file=saved?.checked;
  if(!file){
    const fresh=await hubFiles(repo,fetcher,signal,token);
    file=fresh.files.find(f=>f.path===path);
    check(file && sha===fresh.revision,changed);
  }
  check(root,'Choose a model folder first.');
  await mkdir(root,{recursive:true});
  const parent=await realpath(root);
  const dir=saved?.dir || await mkdtemp(join(parent,'hf-'));
  check(dirname(dir)===parent && /^hf-[\w-]{6}$/.test(basename(dir)) && await realpath(dir)===dir);
  const set=transferSet(file);
  const paths=set.parts.map(part=>join(dir,localName(part)));
  const cleanup=async()=>{
    if(await realpath(dir).catch(()=>null)!==dir)return;
    for(const p of paths)await unlink(p).catch(e=>{if(e.code!=='ENOENT')throw e;});
    await rmdir(dir).catch(()=>{});
  };
  let done=0;
  try {
    saved?.start(dir,set);
    const sizes=await Promise.all(paths.map(statPart));
    const disk=await statfs(dir);
    check(set.bytes-sizes.reduce((a,b)=>a+b,0)+(saved?.extra??0)<=disk.bavail*disk.bsize,'Not enough free disk space.');
    for(const [i,part] of set.parts.entries()){
      signal.throwIfAborted();
      const report=n=>progress(localName(part),done+n,set.bytes);
      report(sizes[i]);
      for(let attempt=0;;attempt++){
        try {
          const url=part.source ? remote(part.source.repo,part.source.revision,part) : remote(repo,sha,part);
          await receive(part,paths[i],url,part.source ? undefined : token,fetcher,signal,report,saved?.marks);
          break;
        } catch(e) {
          if(!saved || signal.aborted || !canRetry(e) || attempt>=3)throw e;
          await delay(1000 * 2**attempt,undefined,{signal});
        }
      }
      done+=part.bytes;
    }
    signal.throwIfAborted();
    return {dir,paths,cleanup,name:file.name,repo,file};
  } catch(err) {
    if(!saved)await cleanup();
    throw err;
  }
}

export async function hubSelection(control, download, signal, catalog) {
  const {dir,paths,name,repo,file} = download;
  signal.throwIfAborted();
  const options = {vision:file?.projector?'yes':'no',context:131072,kv:'int8',drafting:'off',loadAfter:false};
  const match=file && polyMatch(catalog,repo,file.path,file);
  if (match) {
    const {status,family,model}=match.info;
    check(status==='verified',incompatible);
    const set=transferSet(file);
    check(paths.length===set.parts.length && set.parts.every((p,i)=>paths[i]===join(dir,localName(p))),integrity);
    if(file.projector)check(match.projectors.some(([sha,size,name])=>file.projector.hash===sha &&
        file.projector.bytes===size && file.projector.name===name),integrity);
    if (match.info.arch === 'nemochonk') options.context = 32768;
    if (family === 'nemochonk-maya') options.drafting = 'auto';
    return {...options,family,model,gguf_dir:dir};
  }
  if (file?.arch==='nemochonk') {
    // Each conversion needs its own config and tokenizer, even at the same bit depth.
    const id=createHash('sha256').update(file.parts.map(p=>p.hash).join('')).digest('hex').slice(0,16);
    return {...options,family:'nemochonk',model:'hf-'+id,context:32768,gguf_dir:dir,
      custom_label:customLabel(basename(file.name).replace(/\.gguf$/i,''))};
  }
  if (file?.arch==='muse-glimmer' || file?.arch==='muse_glimmer') {
    const id=createHash('sha256').update(file.parts.map(p=>p.hash).join('')).digest('hex').slice(0,16);
    return {...options,family:'muse-glimmer',model:'hf-'+id,context:32768,kv:'int8',gguf_dir:dir,
      custom_label:customLabel(basename(file.name).replace(/\.gguf$/i,''))};
  }
  const flash=file && pinFor(file);
  if(flash && ['qwen','coder','swift','gyro','unsloth'].includes(flash.family)) return {...options,family:flash.family,model:flash.model,gguf_dir:dir};
  const scan = await control.scan(dir,{pictures:!!file?.projector,draft:false,signal});
  signal.throwIfAborted();
  // Older scanners put the publisher/repository in family and a filename
  // stem in model. Neither is an engine selection. Check the whole set.
  const weights=paths.slice(0,file?.count ?? paths.length);
  const build = scan.builds?.find(b => b.can_start && !b.custom && b.family && !/[\\/]/.test(b.family) && b.model &&
    (!catalog?.families || catalog.families.some(f=>f.family===b.family && f.sizes?.some(v=>v.model===b.model))) &&
    weights.every(path=>b.files?.some(f=>f.path===path)) &&
    b.files.every(f=>paths.includes(f.path) && (f.verified==='yes' || (f.verified==='size' && (!file || flash)))));
  if (build) {
    const roles = Object.fromEntries(build.files.filter(f=>/^(?:shard[12]|mmproj)$/.test(f.role)).map(f=>[f.role,f.path]));
    const q4 = build.family === 'qwen4-35b-a3b' && roles.shard1;
    return {...options,family:build.family,model:build.model,...(build.family==='inkling-2-mini'?{context:32768}:{}),gguf_dir:q4 || paths.length>1 ? dir : paths[0],...(q4?{gguf_files:roles}:{})};
  }
  const plan = await control.importPlan(paths[0]);
  signal.throwIfAborted();
  const pick = plan.candidate_selection;
  check(plan.file_set_status === 'plausible' && pick?.family && !/[\\/]/.test(pick.family) && pick.model &&
    !pick.launch_only && !plan.issues?.length,plan.plain_issues?.[0] || incompatible);
  // A mirror may reuse the published filenames and sizes for different weights.
  // Keep the checked base engine, but give unpinned downloads their own install.
  const custom = pick.custom || (file && !flash);
  const label = !pick.custom && repo ? repo.split('/').pop().replace(/-GGUF$/i,'')+'-'+pick.model :
    basename(name || paths[0]).replace(/(-\d{5}-of-\d{5})?\.(gguf|strata)$/i,'');
  return {...options,family:pick.family,model:pick.model,...(pick.family==='inkling-2-mini'?{context:32768}:{}),gguf_dir:custom || paths.length===1 ? paths[0] : dir,
    ...(custom?{custom_label:customLabel(label)}:{})};
}

// Receipts live in the private app state, never in an imported model directory.
// Only unlink exact files we created. A moved, shared or replaced file stays put.
export function hubReceipts(directory) {
  const receipt = model => join(directory,'hub-'+createHash('sha256').update(model).digest('hex')+'.json');
  function identity(path) {
    const st = lstatSync(path,{bigint:true});
    check(st.isFile());
    return [st.dev,st.ino,st.size,st.mtimeNs].join(':');
  }
  function read(model) {
    try { return JSON.parse(readFileSync(receipt(model),'utf8')); } catch { return null; }
  }
  return {
    remember(model,{dir,paths},{family,model:build,custom_label,gguf_dir,gguf_files}) {
      check(/^hf-[\w-]{6}$/.test(basename(dir)));
      const files = paths.map(path=>({name:basename(path),id:identity(path)}));
      writeFileSync(receipt(model),JSON.stringify({dir,files,source:{family,model:build,custom_label,gguf_dir,gguf_files}}),{mode:0o600});
    },
    restore(args) {
      if (!args.hubModel) return args;
      const record = read(args.hubModel);
      check(record && record.source.family === args.family && record.source.model === args.model);
      const {dir,files,source} = record;
      check(realpathSync(dir) === dir && files.every(f=>identity(join(dir,f.name))===f.id),'File integrity check failed.');
      return {...args,...source};
    },
    has(model) { return !!read(model); },
    remove(model,referenced) {
      const record = read(model);
      if (!record) return;
      const {dir,files} = record;
      if (referenced(dir)) return;
      if (/^hf-[\w-]{6}$/.test(basename(dir))) {
        for (const {name,id} of files) {
          if (name !== basename(name) || !/\.(gguf|strata)$/i.test(name)) continue;
          const path = join(dir,name);
          try { if (realpathSync(dir) === dir && identity(path) === id) unlinkSync(path); }
          catch (e) { if (e.code !== 'ENOENT' && e.code !== 'ENOTDIR') throw e; }
        }
        try { rmdirSync(dir); } catch (e) { if (!['ENOENT','ENOTEMPTY'].includes(e.code)) throw e; }
      }
      unlinkSync(receipt(model));
    }
  };
}
