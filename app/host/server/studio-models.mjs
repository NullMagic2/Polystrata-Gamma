// Discover Studio's local GGUFs. Keep the snapshot filenames: the resolved
// blob names do not identify the next shard. Never claim ownership of a cache.
import {createHash} from 'node:crypto';
import {open, readdir, realpath, stat} from 'node:fs/promises';
import {homedir} from 'node:os';
import {basename, join, resolve, sep} from 'node:path';
import {groupedModelFiles, checkHeader} from './hugging-face.mjs';
import {readGGUF} from './gguf.mjs';
import {nemoKFile, nemoKGguf} from './model-resources.mjs';
import {customLabel} from './local-models.mjs';

const entries = dir => readdir(dir, {withFileTypes:true}).catch(() => []);
const unsupported = 'This model is not supported by the installed engine.';

export async function studioModels({home=homedir(), env=process.env}={}) {
  const cache = env.HF_HOME || join(env.XDG_CACHE_HOME || join(home,'.cache'),'huggingface');
  const hub = resolve(env.HF_HUB_CACHE || env.HUGGINGFACE_HUB_CACHE || join(cache,'hub'));
  const studio = resolve(env.UNSLOTH_STUDIO_HOME || join(home,'.unsloth','studio'));
  const found = new Map();

  async function scan(dir, repo, root, depth=0) {
    const files = [];
    for (const entry of await entries(dir)) {
      if (entry.name.startsWith('.')) continue;
      const path = join(dir,entry.name);
      if (entry.isDirectory() && depth < 4) {
        await scan(path,repo,root,depth+1);
      } else if (/\.gguf$/i.test(entry.name) && (entry.isFile() || entry.isSymbolicLink())) {
        const target = await realpath(path).catch(()=>null);
        if (!target?.startsWith(root+sep)) continue;
        const info = await stat(target).catch(()=>null);
        if (info?.isFile()) files.push({rfilename:entry.name,size:info.size,target});
      }
    }
    for (const set of groupedModelFiles(files,false)) {
      const paths = set.parts.map(p=>join(dir,p.path));
      const targets = set.parts.map(p=>files.find(f=>f.rfilename===p.path).target);
      const id = createHash('sha256').update(JSON.stringify(targets)).digest('hex').slice(0,16);
      if (found.has(id)) continue;
      const file = await open(paths[0],'r').catch(()=>null);
      if (!file) continue;
      try {
        const {buffer,bytesRead} = await file.read(Buffer.alloc(65536));
        const arch = checkHeader(buffer.subarray(0,bytesRead));
        if (arch) found.set(id,{id,repo,name:basename(set.name,'.gguf'),bytes:set.bytes,paths,arch});
      } catch { /* Missing, unsupported or still being written. */ }
      finally { await file.close(); }
    }
  }

  const cacheRoot = await realpath(hub).catch(()=>null);
  for (const repo of await entries(hub)) {
    if (!cacheRoot || !repo.isDirectory() || !repo.name.startsWith('models--')) continue;
    const snapshots = join(hub,repo.name,'snapshots');
    for (const rev of await entries(snapshots)) {
      if (rev.isDirectory()) await scan(join(snapshots,rev.name),repo.name.slice(8).replaceAll('--','/'),cacheRoot);
    }
  }
  for (const name of ['exports','outputs','library','models']) {
    const dir = join(studio,name);
    const root = await realpath(dir).catch(()=>null);
    if (root) await scan(dir,'Unsloth Studio',root);
  }
  return [...found.values()].sort((a,b)=>a.name.localeCompare(b.name));
}

// The UI supplies only the discovered ID. Recheck on selection so an evicted
// snapshot cannot become an install pointing to a different set of files.
export async function studioSelection(id, control, options) {
  const item = (await studioModels(options)).find(m=>m.id===id);
  if (!item) throw new Error('Some parts of this model are missing.');
  const {paths,arch,name} = item;
  let tensors=0, expected;
  for (const [i,path] of paths.entries()) {
    const {metadata:m,tensorCount} = readGGUF(path);
    if (i===0) expected=m['split.tensors.count'];
    if ((!i && m['general.architecture']!==arch) || (m['split.no']??0)!==i ||
        (m['split.count']??1)!==paths.length || (m['general.type'] && m['general.type']!=='model'))
      throw new Error('Some parts of this model are missing.');
    tensors+=tensorCount;
  }
  if (expected!=null && tensors!==expected) throw new Error('Some parts of this model are missing.');
  const args={gguf_dir:paths[0],custom_label:customLabel(name),context:32768,kv:'int8',vision:'no',loadAfter:false};
  if (arch==='nemochonk') return {...args,family:'nemochonk',model:'studio-'+id};
  if (arch==='muse-glimmer' || arch==='muse_glimmer') return {...args,family:'muse-glimmer',model:'studio-'+id};
  const pick=await compatiblePick(path=>control.importPlan(path),paths[0]);
  return {...args,family:pick.family,model:pick.model};
}

async function compatiblePick(preview,path) {
  const plan=await preview(path);
  const pick=plan.candidate_selection;
  if (plan.file_set_status!=='plausible' || !pick?.family || !pick.model || pick.launch_only || plan.issues?.length)
    throw new Error(unsupported);
  return pick;
}

// Match the existing library row format. Only send a stable key to the UI,
// never a cache path. Defer preparation and engine validation until Load.
export async function studioLibrary(preview, options) {
  const rows=[];
  for (const {id,arch,name,bytes,paths} of await studioModels(options)) {
    const nemo=arch==='nemochonk';
    const muse=arch==='muse-glimmer' || arch==='muse_glimmer';
    const pick=nemo ? {family:arch,model:'studio-'+id} :
      muse ? {family:'muse-glimmer',model:'studio-'+id} :
      await compatiblePick(preview,paths[0]).catch(()=>null);
    if (!pick) continue;
    const nemoK=nemo && (nemoKFile(name) || nemoKGguf(paths[0]));
    rows.push({model:pick.family+'-studio-'+id,model_name:name,display_name:customLabel(name),
      base_family:pick.family,base_model:pick.model,custom:true,custom_bytes:bytes,diskGb:bytes/2**30,
      ready:true,context:32768,images:'off',nemoK,studioId:id});
  }
  return rows;
}
