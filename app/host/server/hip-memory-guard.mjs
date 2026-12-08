import {existsSync} from 'node:fs';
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
