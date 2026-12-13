// Engine-specific flags live only on the launch copy. A profile change or a
// reboot into the other driver must not turn an automatic choice into an override.
import {capture, flagValue, setFlag} from './native-user-args.mjs';
import {reserveChoice} from './native-resources.mjs';
import {hipMemoryGuard} from './hip-memory-guard.mjs';
import {isPolyConfig} from './polystrata-bridge.mjs';
import {basename} from 'node:path';
import {isHy4, isHy4Gguf} from './hy4.mjs';

// Some multi-shard Flash-Next installs discover the table from --native
// instead of naming its shard. Hy4 uses a separate reader for each format.
export function engramChoices(cfg) {
  if (cfg.args?.includes('--no-ple')) return undefined;
  if (isHy4(cfg)) return isHy4Gguf(cfg) ? ['auto','direct','mmap'] : ['auto','direct'];
  const supported = isPolyConfig(cfg) ? cfg.arch === 'qwen4exp'
    : /^(component:strata-engine|component:strata-q4-lite|strata|strata-flash-next|strata-q4-lite)(\.exe)?$/i.test(basename(cfg.exe ?? '')) &&
      (cfg.args?.some(arg=>arg==='--ple-gguf'||arg==='--ple-io') || /^qwen4exp/.test(cfg.arch??'') ||
        /^qwen3\.8-flash-next-/i.test(cfg.model_name??''));
  return supported ? ['auto','direct','mmap'] : undefined;
}

export function engramMode(cfg) {
  const choices = engramChoices(cfg);
  return choices?.includes(cfg.engram_io) ? cfg.engram_io : choices?.[0];
}

export function withEngram(cfg, choice) {
  const choices = engramChoices(cfg);
  if (!choices) return cfg;
  const mode = choice ?? engramMode(cfg);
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
    next.env = {...cfg.env,STRATA_Q4_PLE_IO:mode};
  for (const key of ['args','user_args']) {
    if(!Array.isArray(cfg[key])) continue;
    next[key] = poly ? cfg[key].filter(f=>f!=='--ple-direct' && f!=='--ple-mmap')
      : setFlag(cfg[key],'--ple-io',null);
  }
  next.args = [...(next.args??[]), ...(poly ? [mode==='mmap'?'--ple-mmap':'--ple-direct']
    : ['--ple-io',mode==='mmap'?'mmap':'direct'])];
  return next;
}

export function polyResources(cfg, request, hardware, sharedRam) {
  const profile = (request.resourceProfile ?? cfg.ui_resource_profile) === 'performance' ? 'performance' : 'work';
  const out = {...cfg,ui_resource_profile:profile};
  const cards = (hardware?.gpus??[]).filter(c=>c.usable!==false && (cfg.backend!=='hip'||c.vendor==='amd'));
  const chosen = cfg.hip_ordinal ?? (Array.isArray(cfg.gpu) ? cfg.gpu[0] : cfg.gpu);
  const card = cards.find(c=>c.index===chosen) ?? cards.find(c=>!c.uma && !c.unified) ?? cards[0];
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
  const target = asked ?? defaults[profile];
  out.args = setFlag(cfg.args,flag,slate ? 0 : target);
  out.args = setFlag(out.args,ramFlag,slate ? 2560 : floor);
  // The Python server merges user_args again after opening the launch copy.
  if (cfg.user_args) out.user_args = setFlag(setFlag(cfg.user_args,flag,null),ramFlag,null);
  if (slate) return out;
  const guarded = hipMemoryGuard({...out,gpu:placed.gpu},hardware);
  if (cfg.gpu === undefined) delete guarded.gpu;
  return guarded;
}
