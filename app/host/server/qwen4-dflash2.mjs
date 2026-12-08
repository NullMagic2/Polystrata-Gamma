import {qwen4LoopPackageReady} from './qwen4-loop-package.mjs';
import {existsSync} from 'node:fs';
import {join} from 'node:path';
import {isQwen4, isQwen4GgufBuild, qwen4BuildOfConfig} from './qwen4.mjs';
import {capture as captureUserArgs, setFlag as setUserFlag, merge as mergeUserArgs} from './native-user-args.mjs';

export function qwen4Dflash2Ready(hardware, root=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
  return process.platform==='linux' && !!root && existsSync(join(root,'strata')) && existsSync(join(root,'qwen4-dflash2.pack')) &&
    (hardware?.gpus??[]).some(g=>/gfx1100\b/.test(String(g.arch??g.name)) && g.usable!==false);
}
/** Launch-only selection: model files and saved engine paths remain reusable with the stock engine. */
export function withQwen4Dflash2(config,hardware,root=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
  if(!isQwen4(config))return config;
  const packagedGguf = root && config.backend === 'hip' && isQwen4GgufBuild(qwen4BuildOfConfig(config));
  if (packagedGguf && config.drafting !== 'dflash2') {
    // Older releases persisted the generated DFlash2 flags as user arguments.
    // Discard only drafter-specific options when switching away from it.
    const draftFlags = ['--draft','--draft-model','--draft-tap','--draft-conf','--draft-fallback'];
    const clean = args => {
      if (!Array.isArray(args) || !args.includes('--draft') || args[args.indexOf('--draft') + 1] !== 'dflash2') return args;
      return [...draftFlags, '--spec'].reduce((out, flag) => setUserFlag(out, flag, null), args);
    };
    const next = {...config};
    for (const key of ['args', 'args_written', 'user_args']) if (Array.isArray(next[key])) next[key] = clean(next[key]);
    if (next.args !== config.args || next.user_args !== config.user_args) {
      if (next.args && !next.args.includes('--spec')) next.args = [...next.args, '--spec', '2'];
      delete next.draft_model;
      delete next.draft_tap;
      config = next;
    }
    if (!config.qwen4_loop && config.drafting !== 'off' &&
        (config.drafting === 'mtp' || (config.mtp !== false && config.qwen4_mtp_mode !== 'off'))) {
      const sidecar = join(root, 'mtp-20261207');
      if (existsSync(join(sidecar, 'source.json'))) {
        if (!['experts.txt','experts.bin','dense.txt','dense.bin'].every(f => existsSync(join(sidecar, f))))
          throw new Error('The packaged Qwen4 MTP files are incomplete. Reinstall PolyStrata to restore them.');
        return {...config, qwen4_mtp:sidecar, ...(config.drafting === 'mtp' ? {mtp:true, qwen4_mtp_mode:'on'} : {})};
      }
    }
  }
  if(!config.qwen4_loop && config.drafting==='off' && qwen4Dflash2Ready(hardware,root)) {
    const next=structuredClone(config);next.mtp=false;delete next.qwen4_mtp;delete next.qwen4_mtp_mode;
    return next;
  }
  const bundledLoop=config.qwen4_loop && config.backend==='hip' && isQwen4GgufBuild(qwen4BuildOfConfig(config));
  if(config.drafting!=='dflash2' && !bundledLoop)return config;
  if(config.qwen4_loop && !qwen4LoopPackageReady(root))throw new Error('Loop needs the updated bundled Qwen4 engine.');
  if(config.backend!=='hip'||!isQwen4GgufBuild(qwen4BuildOfConfig(config))||!qwen4Dflash2Ready(hardware,root))
    throw new Error('Qwen4 DFlash2 requires the bundled RX 7900 XTX engine and a Qwen4 GGUF model.');
  const ids=Array.isArray(config.gpu)?config.gpu:[config.gpu??0];
  if(ids.length!==1 || !(hardware?.gpus??[]).some(g=>ids.includes(g.index)&&/gfx1100\b/.test(String(g.arch??g.name))))
    throw new Error('Qwen4 DFlash2 currently supports one gfx1100 graphics card.');
  if(Number(config.parallel??1)>1)
    throw new Error('Qwen4 DFlash2 and Loop support one concurrent request.');
  if(config.qwen4_loop && config.drafting==='mtp')throw new Error('Choose DFlash2 or Off for drafting with Loop. MTP with Loop is not validated.');
  const next=structuredClone(config);
  next.exe=join(root,'strata');
  next.mtp=false; delete next.qwen4_mtp; delete next.qwen4_mtp_mode;
  if(config.qwen4_loop){next.polystrata_loop_engine=true;next.loop_direct_t1=false;}
  if(config.drafting!=='dflash2') { next.drafting='off'; return next; }
  let mine=captureUserArgs(config);
  for(const flag of ['--mtp','--spec-min-p','--batch-mtp','--mtp-draft-vocab'])mine=setUserFlag(mine,flag,null);
  // Explicit tuning wins. Defaults are for this 8-row checkpoint, not Flash-Next's drafter.
  for(const [flag,value] of [['--spec','8'],['--draft-conf','0.15']])if(!mine.includes(flag))mine=setUserFlag(mine,flag,value);
  for(const [flag,value] of [['--draft','dflash2'],['--draft-model',join(root,'qwen4-dflash2.pack')],['--draft-tap','block-input'],['--draft-fallback','none']])mine=setUserFlag(mine,flag,value);
  next.args=mergeUserArgs(next.args,mine);next.user_args=mine;
  next.draft_model=join(root,'qwen4-dflash2.pack');next.draft_tap='block-input';
  next.env={...(next.env??{}),STRATA_DF2_HEAD:next.env?.STRATA_DF2_HEAD??'n',STRATA_DF2_PRIO:next.env?.STRATA_DF2_PRIO??'1'};
  return next;
}
