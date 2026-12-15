import {existsSync} from 'node:fs';
import os from 'node:os';

export const HIP_STAGED_ENV = Object.freeze({
  STRATA_ARENA_PIN_GIB: 'none',
  STRATA_ARENA_LOCK: '0',
  STRATA_NO_ARENA_THP: '1',
  GPU_PINNED_MIN_XFER_SIZE: '1000000',
});

/** Resolve the primary GPU card for a launch configuration (Main role, last split card, or selected card). */
export function selectMainGpu(config, hardware, {fallbackDiscrete = false} = {}) {
  const cards = (hardware?.gpus ?? []).filter(c => c.usable !== false && (config?.backend !== 'hip' || !c.vendor || c.vendor === 'amd'));
  const roleMain = Object.entries(config?.gpu_roles ?? {}).find(([, role]) => role === 'main')?.[0];
  const chosen = roleMain != null ? Number(roleMain)
    : Array.isArray(config?.gpu) && config.gpu.length > 1 ? config.gpu.at(-1)
    : config?.hip_ordinal ?? (Array.isArray(config?.gpu) ? config.gpu[0] : config?.gpu);
  if (chosen != null) return cards.find(c => c.index === Number(chosen)) ?? null;
  if (cards.length === 1) return cards[0];
  return fallbackDiscrete ? (cards.find(c => !c.uma && !c.unified) ?? cards[0] ?? null) : null;
}

export function usesSlateDriver(config, hardware, opts) {
  return config?.backend === 'hip' && !config?.gpu_none &&
    selectMainGpu(config, hardware, opts)?.reservation_driver === 'slate_xtx_7900';
}

/** Stage pageable HIP transfers and disable multi-tens-of-GiB USERPTR/THP arena registrations on Slate and Linux 7.0+ kernels. */
export function hipStagedEnv(config, hardware, {release = os.release(), localPackage = Boolean(process.env.POLYSTRATA_LOCAL_PACKAGE)} = {}) {
  if (config?.backend !== 'hip' || config?.gpu_none) return config;
  const slate = usesSlateDriver(config, hardware, {fallbackDiscrete: true});
  if (!slate && !(localPackage && !process.env.STRATA_SNAPSHOT_WORLD && /^7\.0\./.test(release))) return config;
  const env = {...config.env};
  for (const [key, fallback] of Object.entries(HIP_STAGED_ENV)) {
    env[key] ??= process.env[key] ?? fallback;
  }
  return {...config, env};
}

/** Bound the HIP engine's free-memory query by Linux's card-wide counter.
 * Applied to the launch copy only; preserves the person's LD_PRELOAD entries. */
export function hipMemoryGuard(config,hardware,library=process.env.POLYSTRATA_MEMORY_GUARD_LIBRARY) {
  if(process.platform!=='linux'||config?.backend!=='hip'||!library||!existsSync(library))return config;
  const ids=Array.isArray(config.gpu)?config.gpu:[config.gpu??0];
  const cards=(hardware?.gpus??[]).filter(g=>ids.includes(g.index));
  if(!cards.length||cards.some(g=>g.uma===true||g.unified===true))return config;
  const preload=String(config.env?.LD_PRELOAD??process.env.LD_PRELOAD??'').split(/[ :]+/).filter(Boolean);
  if(!preload.includes(library))preload.unshift(library);
  return {...config,env:{...config.env,LD_PRELOAD:preload.join(':')}};
}
