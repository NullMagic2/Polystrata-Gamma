import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdir, readdir, copyFile, open, writeFile, rm, readFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { randomBytes } from 'node:crypto';

const mode=process.argv[2]??'dflash2'; const model=process.argv[3]??'iq3_s';
const work = resolve(`work/loop-controls/host-${model}-${mode}-${process.env.LOOP_CHOICE??"on"}`);
await mkdir(work,{recursive:true});
const app = resolve('work/deb-latest/usr/lib/polystrata');
const models = join(work, 'models');
await rm(models, { recursive: true, force: true });
await mkdir(models, { recursive: true });
for (const file of await readdir('/home/x/.local/share/strata/install')) {
  if (/^strata-.*\.json$/.test(file)) await copyFile(join('/home/x/.local/share/strata/install', file), join(models, file));
}
// The test's own settings override the copied model; never edit the user's files.
const testCfgPath=join(models,`strata-${model}.json`);
const testCfg=JSON.parse(await readFile(testCfgPath,'utf8'));
testCfg.log=join(work,'engine.log');
testCfg.exe=resolve('work/dflash2-port/runtime/strata-flash-next');
testCfg.drafting=mode;
if(mode==='off'){delete testCfg.qwen4_mtp;testCfg.mtp=false;}
else if(mode==='mtp')testCfg.mtp=true;
testCfg.vram_reserve_mib=512;
testCfg.user_args=['--vram-reserve-mib','512'];
await writeFile(testCfgPath,JSON.stringify(testCfg));
await mkdir(join(work,'home/data'),{recursive:true});
await writeFile(join(work,'home/data/native-host.json'),JSON.stringify({ramReserveGiB:8}));
const listener = createServer();
await new Promise(r => listener.listen(0, '127.0.0.1', r));
const port = listener.address().port;
await new Promise(r => listener.close(r));
const token = randomBytes(32).toString('hex');
const env = { ...process.env, POLYSTRATA_LOCAL_PACKAGE: '1', POLYSTRATA_QWEN4_DFLASH2_DIR:resolve('work/dflash2-port/runtime'), POLYSTRATA_MEMORY_GUARD_LIBRARY:resolve('work/libpolystrata-memory-guard.so'), POLYSTRATA_CATALOG:'1', POLYSTRATA_ROOT:join(app,'terminal'), STRATA_NO_HANDOVER: '1',
  STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_DIST: resolve('work/Strata-latest/app/host/dist'),
  STRATA_CONTROL_DIR: resolve('work/latest-control'), STRATA_HARNESS_DIR: join(app, 'harness'),
  STRATA_COMPONENTS_DIR: '/home/x/.local/share/strata/components', STRATA_INSTALL_DIR: models,
  STRATA_HOME: join(work, 'home'), STRATA_SETTINGS_FILE: join(work, 'settings.json'),
  STRATA_PROFILE_DIR: join(work, 'profiles'), STRATA_RUNTIME_DIR: join(work, 'runtime'),
  STRATA_PACKAGED: '1', STRATA_REAL_ENGINE: '1', STRATA_NO_ACQUIRE: '1', STRATA_SHUTDOWN_TOKEN: token };
const log = await open(join(work, 'host.log'), 'w');
const host = spawn(join(app, 'node/node'), [resolve('work/Strata-latest/app/host/server/index.mjs')], { env, stdio: ['ignore', log.fd, log.fd] });
const base = `http://127.0.0.1:${port}`;
try {
  let state;
  for (let i = 0; i < 90; i++) {
    if (host.exitCode !== null) throw new Error('Host exited');
    try { state = await (await fetch(base + '/api/native')).json(); } catch {}
    if (state?.available && !state.checking) break;
    await new Promise(r => setTimeout(r, 1000));
  }
  if (!state?.available) throw new Error(state?.error || 'Control did not answer');
  const saved = state.installed?.models ?? [];
  const catalogIds = new Set(state.catalog.families.flatMap(f => f.sizes.map(s => s.id)));
  const summary = saved.map(m => ({ model: m.model, ready: m.ready, listed: catalogIds.has(m.model), context: m.context, missing: m.missing, issues: m.issue_codes }));
  console.log(JSON.stringify(summary, null, 2));
  if (summary.length !== 3 || summary.some(m => !m.ready || !m.listed)) throw new Error('Saved models missing or unavailable');

  // Refuse to create a second engine alongside another running inference process.
  for(const pid of await readdir('/proc')){
    if(!/^\d+$/.test(pid))continue;
    try{const args=(await readFile(`/proc/${pid}/cmdline`)).toString().split('\0');
      const name=args[0].split('/').pop();
      if(/^strata(?:-poly|-q4-lite)?$/.test(name)&&args.includes('--serve'))throw new Error('EXTERNAL_ENGINE_ACTIVE');
    }catch(e){if(e.message==='EXTERNAL_ENGINE_ACTIVE')throw e;}
  }
  const sample=async()=>{
    const mem=await readFile('/proc/meminfo','utf8');
    const ram=Number(mem.match(/^MemAvailable:\s+(\d+)/m)[1])*1024/2**30;
    const total=Number(await readFile('/sys/class/drm/card1/device/mem_info_vram_total','utf8'));
    const used=Number(await readFile('/sys/class/drm/card1/device/mem_info_vram_used','utf8'));
    return {ramAvailableGiB:ram,gpuFreeGiB:(total-used)/2**30};
  };
  const before=await sample();if(before.gpuFreeGiB<8)throw new Error('Not enough free GPU memory for an isolated load check');
  console.log('Before:',before);
  const start=await fetch(base+'/api/native/operations',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({kind:'load',args:{model,resourceProfile:'work',vision:'yes',multiple:false,values:{drafting:mode,flash_loop:process.env.LOOP_CHOICE??'on'}}})});
  const operation=await start.json();if(!start.ok)throw new Error(JSON.stringify(operation));
  let instance,config,minimum=before,checked=false;
  for(let i=0;i<180;i++){
    state=await (await fetch(base+'/api/native')).json();
    const job=state.jobs.find(j=>j.id===operation.id);
    if(job?.state==='error')throw new Error(job.error??job.summary);
    instance=state.instances.find(i=>i.model===model);
    if(instance&&!checked){
      for(const file of await readdir(work,{recursive:true}))if(file.endsWith(instance.id+'.json')){config=JSON.parse(await readFile(join(work,file),'utf8'));break;}
      if(config){
        const at=config.args.indexOf('--vram-reserve-mib');
        if(Number(config.env?.STRATA_RAM_KEEP_GIB)!==8||Number(config.args[at+1])!==512)throw new Error('Launch copy did not receive the Work reserves');
        if(!config.polystrata_flash_loop_engine || !config.args.includes('--loop-adapter'))throw new Error('Loop launch marker or adapter missing');
        console.log('Launch reserves:',{ramGiB:Number(config.env.STRATA_RAM_KEEP_GIB),vramMiB:Number(config.args[at+1]),context:config.args[config.args.indexOf('--max-context')+1]});checked=true;
      }
    }
    const now=await sample();minimum={ramAvailableGiB:Math.min(minimum.ramAvailableGiB,now.ramAvailableGiB),gpuFreeGiB:Math.min(minimum.gpuFreeGiB,now.gpuFreeGiB)};
    if(instance?.status==='ready')break;
    if(i%10===0)console.log('Loading:',job?.summary,now);
    await new Promise(r=>setTimeout(r,1000));
  }
  if(instance?.status!=='ready')throw new Error('Model did not become ready within the test window');
  if(!config)throw new Error('Run config not found');
  const trials=[];
  const prompts=[
    ['warmup','Reply with OK.',8],
    ['explanation','Explain how a CPU cache works, using a concrete example, then describe three reasons a program can run slowly. Give enough detail for a programmer.',128],
    ['code','Write a Python function that merges overlapping intervals. Include type hints and a short demonstration with edge cases.',128],
    ['long_prompt', 'Reference notes:\n'+Array.from({length:256},(_,i)=>`Record ${i}: warehouse ${(i*7)%13} has ${(i*17)%97} blue units and ${(i*11)%43} red units.`).join('\n')+'\nExplain a robust procedure to aggregate these records by warehouse and validate the totals. Include pseudocode.',128]
  ];
  for(const [kind,prompt,max_tokens] of prompts.map(([k,p,n])=>[k,p,n===128?Number(process.env.BENCH_TOKENS??128):n])){
    const started=performance.now();
    const completion=await fetch(`http://127.0.0.1:${instance.port}/v1/chat/completions`,{method:'POST',headers:{'content-type':'application/json',authorization:`Bearer ${config.api_key}`},body:JSON.stringify({model:instance.apiModelId,messages:[{role:'user',content:prompt}],max_tokens,temperature:0,reasoning_effort:kind==='code'?'high':'none',seed:42}),signal:AbortSignal.timeout(240000)});
    const answer=await completion.json();if(!completion.ok)throw new Error(JSON.stringify(answer));
    const memory=await sample();
    const metrics=await(await fetch(`http://127.0.0.1:${instance.port}/metrics`,{headers:{authorization:`Bearer ${config.api_key}`}})).json();
    trials.push({kind,elapsedMs:performance.now()-started,usage:answer.usage,timings:answer.timings,answer:answer.choices?.[0]?.message,metrics,memory});
    await writeFile(join(work,'trials.json'),JSON.stringify({mode,model,trials},null,2));
    console.log('Trial:',kind,trials.at(-1).elapsedMs,answer.usage,memory);
    if(memory.ramAvailableGiB<8||memory.gpuFreeGiB<0.5)throw new Error('Memory reserve not kept');
  }
  const after=await sample();
  console.log('After load and reply:',after);
  if(after.ramAvailableGiB<8)throw new Error('The live RAM reserve was not kept');
  if(after.gpuFreeGiB<0.5)throw new Error('The live GPU reserve was not kept');
  const result={ok:true,before,minimum,after,reserveRamGiB:Number(config.env.STRATA_RAM_KEEP_GIB),reserveGpuMiB:Number(config.args[config.args.indexOf('--vram-reserve-mib')+1]),trials:trials.map(t=>({kind:t.kind,elapsedMs:t.elapsedMs,usage:t.usage})),context:config.args[config.args.indexOf('--max-context')+1]};
  await writeFile(join(work,'result.json'),JSON.stringify(result,null,2));console.log('PASS:',result);
  await fetch(base+`/api/native/instances/${instance.id}/unload`,{method:'POST',headers:{'content-type':'application/json'},body:'{}'});

} finally {
  try { await fetch(base + '/api/control/shutdown', { method: 'POST', headers: { 'x-strata-shutdown': token } }); } catch {}
  await Promise.race([new Promise(r => host.once('exit', r)), new Promise(r => setTimeout(r, 15000))]);
  if (host.exitCode === null) host.kill('SIGTERM');
  await log.close();
}
