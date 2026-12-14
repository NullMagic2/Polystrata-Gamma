import {existsSync} from 'node:fs';
import {join} from 'node:path';
import {setFlag, capture} from './native-user-args.mjs';
export const FLASH_LOOP_CHOICES = ['off','on','twice'];
export const isFlashNext = config => /^qwen3\.8-flash-next-/i.test(config?.model_name??'');
const compatible = g => (!g.vendor || g.vendor === 'amd') && g.usable !== false && /\bgfx1100\b/i.test(String(g.arch || g.name));
const ordinal = value => /^\d+$/.test(String(value).trim()) && ['number','string'].includes(typeof value) ? Number(value) : NaN;
export function flashNextLoopReady(hardware, root=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
  return process.platform==='linux' && !!root && ['strata-flash-next','loop-supported.json'].every(f=>existsSync(join(root,f))) &&
    (hardware?.gpus??[]).some(compatible);
}
/** Launch copy only. Saved files retain their stock engine and MTP sidecar. */
export function withFlashNextLoop(config,hardware,root=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
  if(!isFlashNext(config)||config.flash_loop==null)return config;
  if(!FLASH_LOOP_CHOICES.includes(config.flash_loop))throw new Error('Choose Off, 1 Pass or 2 Passes for Loop.');
  let args=[...(config.args??[])];
  for(const flag of ['--loop-adapter','--loop-passes'])args=setFlag(args,flag,null);
  if(config.flash_loop==='off')return {...config,args};
  if(config.backend!=='hip'||!flashNextLoopReady(hardware,root))throw new Error('Flash Next Loop requires the bundled gfx1100 engine and adapter.');
  const cards=hardware.gpus.filter(compatible);
  const ids=Array.isArray(config.gpu)?config.gpu:[config.gpu??(cards.length===1?cards[0].index:0)];
  const gpu=ordinal(ids[0]);
  if(config.gpu_none || ids.length!==1 || !cards.some(g=>ordinal(g.index)===gpu) ||
     (config.hip_ordinal!=null && String(config.hip_ordinal).trim() && ordinal(config.hip_ordinal)!==gpu)){
    const detected=cards.map(g=>g.index).join(', ');
    throw new Error(`Flash Next Loop GPU selection failed. Selected: ${config.gpu_none?'off':ids.join(', ')||'none'}. HIP override: ${config.hip_ordinal??'none'}. Usable gfx1100: ${detected}.`);
  }
  if(Number(config.parallel??1)>1)throw new Error('Loop supports one concurrent request.');
  const drafting=config.drafting??'auto';
  if(drafting!=='off'&&drafting!=='dflash2'&&drafting!=='auto')throw new Error('Choose DFlash2 or Off for drafting with Loop.');
  const passes=config.flash_loop==='twice'?3:2;
  for(const flag of ['--mtp','--spec-min-p','--batch','--batch-mtp'])args=setFlag(args,flag,null);
  args=setFlag(args,'--loop-adapter',join(root,'flash-next-loop/ckpt_final.safetensors'));
  args=setFlag(args,'--loop-passes',String(passes));
  const next={...config,gpu,args,exe:join(root,'strata-flash-next'),parallel:1,mtp:false,loop_direct_t1:false,polystrata_flash_loop_engine:true,
    env:{...config.env,POLYSTRATA_HIP_WORKSPACE_MIB:config.env?.POLYSTRATA_HIP_WORKSPACE_MIB??String(1024*passes)}};
  if(drafting==='off'){next.args=setFlag(next.args,'--spec','2');return next;}
  next.drafting='dflash2';next.draft_model=join(root,'flash-next-loop/dflash2.pack');
  next.env.STRATA_DF2_HEAD??='n';next.env.STRATA_DF2_PRIO??='1';
  for(const [flag,value] of [['--draft','dflash2'],['--draft-model',next.draft_model],['--draft-fallback','none']])next.args=setFlag(next.args,flag,value);
  const mine=capture(config);
  for(const [flag,value] of [['--spec','6'],['--draft-conf','0.35']])if(!mine.includes(flag))next.args=setFlag(next.args,flag,value);
  return next;
}
