// Engine-specific flags live only on the launch copy. A profile change or a
// reboot into the other driver must not turn an automatic choice into an override.
import {capture, flagValue, setFlag} from './native-user-args.mjs';
import {reserveChoice} from './native-resources.mjs';
import {hipMemoryGuard, hipStagedEnv, selectMainGpu} from './hip-memory-guard.mjs';
import {isPolyConfig} from './polystrata-bridge.mjs';
import {freemem} from 'node:os';
import {basename, resolve} from 'node:path';
import {statSync,readFileSync,realpathSync} from 'node:fs';
import {readGGUF} from './gguf.mjs';
import {isHy4, isHy4Gguf} from './hy4.mjs';
import {isFlashNextShape} from './model-capabilities.mjs';

// Some multi-shard Flash-Next installs discover the table from --native
// instead of naming its shard. Hy4 uses a separate reader for each format.
// GGUF component:strata-q4-lite resolves to strata. The separate .strata
// executable accepts different flags and does not implement KV streaming.
const ggufQ4 = cfg => cfg.args?.includes('--native-dense-gguf') && cfg.args?.includes('--ple-gguf');
function splitEngine(cfg,hardware) {
  const root = process.env.POLYSTRATA_QWEN4_DFLASH2_DIR;
  if (!root || cfg.backend !== 'hip') return;
  const poly = isPolyConfig(cfg);
  const flash = !ggufQ4(cfg) && (cfg.exe === 'component:strata-engine' || basename(cfg.exe ?? '')==='strata-flash-next');
  if (!poly && ((!ggufQ4(cfg) && !flash) || Number(cfg.parallel ?? 1)>1 || cfg.args.includes('--layer-split'))) return;
  try {
    const exe = resolve(root,poly?'strata-poly':flash?'strata-flash-next':'strata');
    const built = JSON.parse(readFileSync(resolve(root,'BUILD.json'),'utf8'));
    if (!built.engram_ssd_bytes) return;
    if (poly) return realpathSync(cfg.exe) === realpathSync(exe) || statSync(cfg.exe).ino===statSync(exe).ino ? exe : undefined;
    const ids = Array.isArray(cfg.gpu) ? cfg.gpu : [cfg.gpu ?? 0];
    if (ids.length===1 && hardware?.gpus?.some(g=>g.index===ids[0] && /gfx1100\b/.test(g.arch??g.name) && g.usable!==false)) {
      if (statSync(exe).isFile()) return exe;
    }
  } catch { /* External or older engine. */ }
}

export function engramChoices(cfg,hardware) {
  if (cfg.args?.includes('--no-ple')) return undefined;
  if (isHy4(cfg)) return isHy4Gguf(cfg) ? ['auto','direct','mmap'] : ['auto','direct'];
  const supported = isPolyConfig(cfg) ? cfg.arch === 'qwen4exp'
    : /^(component:strata-engine|component:strata-q4-lite|strata|strata-flash-next|strata-q4-lite)(\.exe)?$/i.test(basename(cfg.exe ?? '')) &&
      (cfg.args?.some(arg=>arg==='--ple-gguf'||arg==='--ple-io') || /^qwen4exp/.test(cfg.arch??'') ||
        isFlashNextShape(cfg));
  if (!supported) return;
  const choices = ['auto','direct','mmap'];
  if (splitEngine(cfg,hardware)) {
    const count = Math.ceil((engramBytes(cfg) ?? 0) / 2**30);
    for (let i=0; i<count; i++) choices.push('ssd'+i);
  }
  return choices;
}

export function engramMode(cfg,hardware) {
  const choices = engramChoices(cfg,hardware);
  if (choices && !choices.includes('ssd0') && ggufQ4(cfg) && !cfg.engram_io && !cfg.args?.includes('--ple-io') && !cfg.user_args?.includes('--ple-io')) return 'direct';
  return choices?.includes(cfg.engram_io) ? cfg.engram_io : choices?.[0];
}

// A budget limits the direct reader's RAM cache, never the OS page cache.
// Only inspect GGUF headers, once per file identity, including split models.
const tableSizes = new Map();
function tableSize(path) {
  const st = statSync(path);
  if (!st.isFile()) return;
  const key = [st.dev,st.ino,st.size,st.mtimeMs,st.ctimeMs].join(':');
  if (!tableSizes.has(key)) {
    if (tableSizes.size >= 128) tableSizes.delete(tableSizes.keys().next().value);
    let info;
    try {
      const {engramBytes,metadata} = readGGUF(path);
      const context = metadata[metadata['general.architecture']+'.context_length'];
      info = {engramBytes, context:Number.isSafeInteger(context) && context>0 ? context : undefined};
    } catch { /* unsupported header */ }
    tableSizes.set(key, info);
  }
  return tableSizes.get(key);
}

export function modelLimit(cfg) {
  const get = flag => flagValue(cfg.user_args,flag) ?? flagValue(cfg.args,flag);
  const path = get('--native-dense-gguf') || get('--model') || get('--native');
  if (path?.toLowerCase().endsWith('.gguf')) {
    try { return tableSize(resolve(cfg.cwd || '.',path))?.context; } catch { /* incomplete file */ }
  }
}

export function engramBytes(cfg) {
  if (isHy4(cfg)) return;
  const get = flag => flagValue(cfg.user_args,flag) ?? flagValue(cfg.args,flag);
  const separate = get('--ple-gguf');
  const file = separate || get('--model') || get('--native');
  if (!file?.toLowerCase().endsWith('.gguf')) return;
  const first = resolve(cfg.cwd || '.',file);
  try {
    const width = tableSize(first)?.engramBytes;
    const split = !separate && first.match(/-00001-of-(\d{5})\.gguf$/i);
    if (width || !split || Number(split[1]) > 64) return width;
    for (let i=2; i<=Number(split[1]); i++) {
      const part = first.slice(0,-split[0].length) + split[0].replace('00001',String(i).padStart(5,'0'));
      const bytes = tableSize(part)?.engramBytes;
      if (bytes) return bytes;
    }
  } catch { /* Missing or incomplete model. Keep the engine's default cache. */ }
}

export function offloadPatch(values) {
  return Object.fromEntries(['context_io','engram_io']
    .filter(id => values?.[id] != null).map(id => [id,values[id]]));
}

export function withEngram(cfg, choice, hardware) {
  const choices = engramChoices(cfg,hardware);
  if (!choices) return cfg;
  const mode = choice ?? engramMode(cfg,hardware);
  if (!choices.includes(mode)) throw new Error('Unsupported Engram mode for this engine.');
  if (isHy4(cfg)) {
    if (mode === 'auto') return cfg;
    const io = isHy4Gguf(cfg) ? {STRATA_HY4_FLASH_ENGRAM_IO:mode} : {HY4_ENGRAM_ODIRECT:'1'};
    return {...cfg,env:{...cfg.env,...io}};
  }
  const poly = isPolyConfig(cfg);
  if (mode === 'auto' && (!poly || cfg.ui_resource_profile !== 'work' ||
      cfg.env?.STRATA_PLE_DIRECT != null || process.env.STRATA_PLE_DIRECT != null ||
      [cfg.args,cfg.user_args].some(a=>a?.some(f=>f==='--ple-direct'||f==='--ple-mmap')))) return cfg;
  const next = {...cfg};
  if (/^(component:)?strata-q4-lite(\.exe)?$/i.test(basename(cfg.exe ?? '')))
    next.env = {...cfg.env,STRATA_Q4_PLE_IO:mode.startsWith("ssd") ? "direct" : mode};
  for (const key of ['args','user_args']) {
    if(!Array.isArray(cfg[key])) continue;
    next[key] = poly ? cfg[key].filter(f=>f!=='--ple-direct' && f!=='--ple-mmap')
      : setFlag(cfg[key],'--ple-io',null);
  }
  next.args = [...(next.args??[]), ...(poly ? [mode==='mmap'?'--ple-mmap':'--ple-direct']
    : ['--ple-io',mode==='mmap'?'mmap':'direct'])];
  if (mode.startsWith('ssd')) {
    const exe = splitEngine(cfg,hardware);
    if (!exe) throw new Error('This engine cannot split the Engram table.');
    next.exe = exe;
    next.env = {...next.env,GAMMA_ENGRAM_SSD_BYTES:String(Number(mode.slice(3))*2**30)};
  }
  return next;
}

export function polyResources(cfg, request, hardware, sharedRam) {
  const profile = (request.resourceProfile ?? cfg.ui_resource_profile) === 'performance' ? 'performance' : 'work';
  const out = {...cfg,ui_resource_profile:profile};
  const card = selectMainGpu(cfg,hardware,{fallbackDiscrete:true});
  const placed = {...cfg,gpu:cfg.gpu??card?.index};
  const mine = capture(cfg);
  const {asked,defaults} = reserveChoice({...placed,user_args:mine},hardware,request.values);
  const slate = cfg.backend==='hip' && !cfg.gpu_none && card?.reservation_driver==='slate_xtx_7900';
  if (cfg.gpu_none || cfg.backend==='metal') return out;
  const flag = '--vram-reserve-mib';
  const ramFlag = '--conversation-cache-min-free-mib';
  // Poly's own cache and host-pressure controller use different switches
  // from Flash-Next. Never pass --pool-workers or --ram-keep-gib to Poly.
  const ram = sharedRam ?? cfg.env?.STRATA_RAM_KEEP_GIB ?? cfg.env?.STRATA_RESIDENT_HEADROOM_GIB;
  const ownFloor = flagValue(mine,ramFlag) ?? flagValue(cfg.args,ramFlag);
  const floor = ram != null ? Math.round(Number(ram)*1024) :
    ownFloor ?? (profile==='work' ? Math.max(2560,Math.round((hardware?.ram_gb||0)*1024*.2)) : 2560);
  // Slate protects the desktop. Leave cache sizing to Poly unless the user set a reserve.
  out.args = setFlag(cfg.args,flag,asked ?? (slate ? 0 : defaults[profile]));
  if (cfg.arch === 'nemochonk') {
    if (!card || !/^gfx1100(?:$|:)/.test(card.arch) || (Array.isArray(cfg.gpu) && cfg.gpu.length !== 1))
      throw new Error('NemoChonk requires one AMD gfx1100 GPU.');
    if (cfg.user_args) out.user_args = setFlag(cfg.user_args,flag,null);
    // HIP registering an entire MoE file can pin tens of GiB. Use staged copies
    // on Slate and when pinning would violate the host's free-memory floor.
    const model = flagValue(cfg.args,'--model');
    const split = /-00001-of-\d{5}\.gguf$/i.test(model ?? '');
    const staged = hipStagedEnv(out,hardware);
    if (slate || split || !model || statSync(resolve(cfg.cwd || '.',model)).size + floor*2**20 > freemem() ||
        staged.env?.STRATA_ARENA_LOCK === '0') {
      staged.env = {...staged.env,NC_REGISTER:'0'};
      // Keep cold experts in the OS page cache on the release engine.
      if (cfg.nemo_k) staged.env.MAYA_NC_DIRECT_IO = '0';
    }
    if (cfg.ui_low_ram_mode === 'mmap') {
      staged.env = {...staged.env, MAYA_NC_CPU_MMAP: '1'};
    } else if (cfg.ui_low_ram_mode === 'resident') {
      staged.env = {...staged.env, MAYA_NC_CPU_MMAP: '0', MAYA_NC_CPU_COPY: '1'};
    }
    return slate ? staged : hipMemoryGuard(staged,hardware);
  }
  out.args = setFlag(out.args,ramFlag,floor);
  // Park conversations automatically above the free-RAM floor, keep enough checkpoints
  // across long hybrid-GDN chats, and cache the static system+tools prefix across sessions.
  const hasFlag = (name) => flagValue(mine, name) != null || flagValue(out.args, name) != null;
  if (!hasFlag('--conversation-cache-mib')) out.args = setFlag(out.args, '--conversation-cache-mib', 'auto');
  if (!hasFlag('--prompt-cache')) out.args = setFlag(out.args, '--prompt-cache', 16);
  if (out.shared_prefix_mib === undefined && !hasFlag('--shared-prefix-mib')) out.shared_prefix_mib = 512;
  // The Python server merges user_args again after opening the launch copy.
  if (cfg.user_args) out.user_args = setFlag(setFlag(cfg.user_args,flag,null),ramFlag,null);
  const staged = hipStagedEnv(out,hardware);
  if (slate) return staged;
  const guarded = hipMemoryGuard({...staged,gpu:placed.gpu},hardware);
  if (cfg.gpu === undefined) delete guarded.gpu;
  return guarded;
}

// Return the GPU window in tokens. Keep native engines' larger staging minimum.
// Custom block/sparse caches and batched Poly sessions own the same KV buffers.
export function contextWindow(cfg) {
  if (cfg.gpu_none || !['hip','cuda'].includes(cfg.backend)) return;
  const flags = [...(cfg.args ?? []), ...(cfg.user_args ?? [])];
  if (flags.some(a => ['--kv-block-cache','--kv-block-stage-above','--basinkv','--kv-sparse'].includes(a))
      || cfg.basinkv || cfg.attention_mode === 'subquadratic' || Number(flagValue(flags,'--batch')) > 0) return;
  if (isPolyConfig(cfg)) {
    if (['qwen4exp','qwen35moe','clover_moe'].includes(cfg.arch)) return 8192;
    return;
  }
  const exe = basename(cfg.exe ?? '').replace(/\.exe$/i, '');
  if (!(exe === 'component:strata-q4-lite' && ggufQ4(cfg)) && !['component:strata-engine','strata','strata-flash-next'].includes(exe)) return;
  if (flags.includes('--kv-resident') || flags.includes('--ple-gguf') || isFlashNextShape(cfg) ||
      /^qwen4exp/.test(cfg.arch ?? '')) return 32768;
}

export function contextMode(cfg) {
  if (!contextWindow(cfg)) return;
  return ['ram','gpu','ram25','ram50','ram75','ram32','max'].includes(cfg.context_io) ? cfg.context_io : 'auto';
}

export function withContext(cfg, choice, size = cfg.context_k) {
  const limit = modelLimit(cfg);
  const total = Number(flagValue(cfg.user_args,'--max-context') ?? flagValue(cfg.args,'--max-context'));
  if (limit && total > limit) throw new Error('The selected context exceeds the model context length.');
  const mode = choice ?? contextMode(cfg);
  if (!mode || mode === 'auto') return cfg;
  const window = contextWindow(cfg);
  if (!window || !['ram','gpu','ram25','ram50','ram75','ram32','max'].includes(mode)) throw new Error('Unsupported context cache mode for this engine.');
  const next = {...cfg};
  // The Python launcher merges user_args after reading the config. Strip the
  // conflicting placement flags from both launch lists, leaving saved flags intact.
  for (const key of ['args','user_args']) {
    if (Array.isArray(cfg[key])) next[key] = setFlag(cfg[key], '--kv-resident', null).filter(a => a !== '--kv-whole');
  }
  const args = next.args ?? [];
  if (mode !== 'gpu') {
    const context = total;
    if (context > 0 && context <= window) return cfg; // A shorter prompt limit fits entirely on the GPU.
    // Percentage is the offloaded share at full context. Never mutate --max-context.
    if (mode !== 'ram') {
      const fraction = mode === 'max' ? 1 : Number(mode.slice(3))/100;
      if (!Number.isSafeInteger(context) || context <= window) throw new Error('Context length unavailable for offloading.');
      const resident = mode === 'ram32' ? Math.min(32768,context-256) : Math.max(window,Math.ceil(context*(1-fraction)/256)*256);
      next.args = [...args,'--kv-resident',String(resident)];
      return next;
    }
    const requested = size == null || size === 'auto' ? window : Number(size)*1024;
    if (![8,16,32,64,128,256].includes(requested/1024) || requested < window)
      throw new Error('Unsupported GPU context window for this engine.');
    // A smaller context selected later uses the default window for this load.
    const resident = context > 0 && requested >= context ? window : requested;
    next.args = [...args,'--kv-resident',String(resident)];
  } else if (isPolyConfig(cfg)) {
    next.args = [...args,'--kv-whole'];
  } else {
    next.args = [...args,'--kv-resident','0'];
  }
  return next;
}

// Set only on the launch copy. Linux reads MemTotal at allocation time, so
// an absent/stale hardware snapshot cannot weaken the 10% minimum headroom.
export function offloadLaunch(launch, values, hardware, original, keepGiB, budgetMiB = null) {
  const bundled = splitEngine(launch,hardware);
  const mode = values?.engram_io ?? engramMode(launch,hardware);
  // Auto streams on demand. The engine's "auto" SSD byte setting would
  // eagerly copy up to the entire offload budget before loading the experts.
  const stream = mode === 'auto' && launch.backend === 'hip' && !isHy4(launch)
    && engramChoices(launch,hardware)?.includes('direct');
  const io = withEngram(launch,stream ? 'direct' : mode,hardware);
  const context = values?.context_io ?? contextMode(io);
  const length = Number(flagValue(io.user_args,'--max-context') ?? flagValue(io.args,'--max-context'));
  const flags = [...(io.args??[]),...(io.user_args??[])];
  const automatic = bundled && context === 'auto' && length > 32768 && contextWindow(io)
    && !io.user_args?.includes('--kv-whole') && !flags.includes('--kv-resident');
  // A fixed resident ring reads cold rows from RAM for each new prompt token
  // beyond 32K. Poly's block cache stages long reads on the GPU and retains
  // the full context in RAM for decode. Keep explicit placements unchanged.
  const format = flagValue(io.user_args,'--kv') ?? flagValue(io.args,'--kv') ?? 'fp16';
  const blockCache = automatic && isPolyConfig(io) && io.arch === 'qwen4exp'
    && Number(io.parallel ?? 1) === 1 && !flags.includes('--layer-split')
    && (!Array.isArray(io.gpu) || io.gpu.length === 1)
    && ['fp16','q8_0','q4_0','nvfp4'].includes(format);
  const cfg = blockCache
    ? {...io,args:[...io.args.filter(a=>a!=='--kv-whole'),'--kv-block-cache','4096','--kv-block-stage-above','32768']}
    : withContext(io,automatic ? 'ram32' : context);
  const resident = Number(flagValue(cfg.user_args,'--kv-resident') ?? flagValue(cfg.args,'--kv-resident'));
  const split = mode?.startsWith('ssd');
  const exe = bundled && (stream || (resident > 0 && cfg.exe?.startsWith('component:') && contextWindow(cfg))) ? bundled : cfg.exe;
  const flash = basename(exe ?? '') === 'strata-flash-next';
  if (!stream && !split && !blockCache && !(resident > 0) && !flash) return cfg;
  const reserves = [Number(keepGiB)*1024];
  for (const key of ['STRATA_RAM_KEEP_GIB','STRATA_RESIDENT_HEADROOM_GIB'])
    reserves.push(Number(original.env?.[key])*1024);
  for (const args of [original.args,original.user_args]) {
    reserves.push(Number(flagValue(args,'--ram-keep-gib'))*1024,
      Number(flagValue(args,'--ram-reserve-mib')), Number(flagValue(args,'--conversation-cache-min-free-mib')));
  }
  // Flash loads its expert arena after Engram and KV. Give the arena,
  // resident fallback and parked conversations the same physical RAM floor.
  if (flash) {
    const fraction = cfg.ui_resource_profile === 'work' && !keepGiB ? 0.2 : 0.1;
    reserves.push(2560, Number(hardware?.ram_gb) * 1024 * fraction);
  }
  const keep = Math.ceil(Math.max(0,...reserves.filter(Number.isFinite)));
  const next = {...cfg,exe,env:{...cfg.env,GAMMA_OFFLOAD_KEEP_MIB:String(keep)}};
  next.env.GAMMA_OFFLOAD_BUDGET_MIB = String(budgetMiB ?? 0);
  if (!split) {
    delete next.env.GAMMA_ENGRAM_SSD_BYTES;
    if (process.env.GAMMA_ENGRAM_SSD_BYTES) next.env.GAMMA_ENGRAM_SSD_BYTES = '';
  }
  if (flash) {
    next.env.STRATA_RAM_KEEP_GIB = String(keep / 1024);
    next.env.STRATA_RESIDENT_HEADROOM_GIB = String(keep / 1024);
    next.args = setFlag(setFlag(next.args,'--ram-keep-gib',null),'--conversation-cache-min-free-mib',keep);
    if (next.user_args) next.user_args = setFlag(setFlag(next.user_args,'--ram-keep-gib',null),'--conversation-cache-min-free-mib',null);
  }
  return next;
}
