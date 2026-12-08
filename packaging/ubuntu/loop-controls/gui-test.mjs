import {chromium} from '../Strata-latest/app/host/node_modules/playwright-core/index.mjs';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdir, readdir, copyFile, open, writeFile, rm, readFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { randomBytes } from 'node:crypto';

const mode=process.argv[2]??'dflash2'; const model=process.argv[3]??'qwen4-35b-a3b-ud-iq4_xs';
const work = resolve('work/loop-controls/gui-test');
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
testCfg.exe=resolve('work/dflash2-port/runtime/strata');
testCfg.drafting=mode;testCfg.qwen4_loop_passes=3;
if(mode==='off'){delete testCfg.qwen4_mtp;testCfg.mtp=false;}
else if(mode==='mtp')testCfg.mtp=true;
testCfg.vram_reserve_mib=6144;
testCfg.user_args=['--vram-reserve-mib','6144'];
await writeFile(testCfgPath,JSON.stringify(testCfg));
await mkdir(join(work,'home/data'),{recursive:true});
await writeFile(join(work,'home/data/native-host.json'),JSON.stringify({ramReserveGiB:32}));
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

  const browser=await chromium.launch({executablePath:'/snap/chromium/current/usr/lib/chromium-browser/chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
  try {
   const page=await browser.newPage({viewport:{width:1440,height:1100}});
   page.setDefaultTimeout(10000);
   const errors=[];page.on('pageerror',e=>errors.push(e.message));
   await page.goto(base);await page.waitForTimeout(2500);console.log('INITIAL',(await page.locator('body').innerText()).slice(0,1800));
   if(await page.getByRole('button',{name:/Ir direto para o aplicativo/}).count()){await page.getByRole('button',{name:/Ir direto para o aplicativo/}).click();await page.getByRole('button',{name:/Ir direto para o aplicativo/}).waitFor({state:'hidden'});}
   if(!(await page.locator('button.family-trigger').count())){await page.locator('button.chat-model-picker').click();await page.getByRole('menuitem',{name:'Gerenciar modelos…',exact:true}).click();}
   await page.locator('button.family-trigger').click();
   console.log('FAMILIES',await page.getByRole('menuitemradio').allTextContents());await page.getByRole('menuitemradio',{name:/Qwen4-35B-A3B/}).click();
   await page.waitForTimeout(800);
   const openModels=async()=>{
    await page.locator('button.family-trigger,button.chat-model-picker').first().waitFor({state:'visible'});
    if(!(await page.locator('button.family-trigger').count())){await page.locator('button.chat-model-picker').click();await page.getByRole('menuitem',{name:'Gerenciar modelos…',exact:true}).click();}
   };
   for(let visit=0;visit<3;visit++){
    await openModels();await page.locator('button.family-trigger').waitFor();await page.waitForTimeout(600);if(visit===2){await page.locator('button.family-trigger').click();await page.getByRole('menuitemradio',{name:/Qwen4-35B-A3B/}).click();await page.waitForTimeout(400);}
    const loop=page.getByRole('combobox',{name:/Loop/i});
    const drafting=page.getByRole('combobox',{name:'Previsão',exact:true});
    console.log('VISIT',visit,await loop.innerText(),await drafting.innerText());
    if(!(await loop.innerText()).includes('2 passagens'))throw new Error('Saved extra-pass count reset after navigation');
    if(!(await drafting.innerText()).includes('DFlash2'))throw new Error('Saved drafter reset after navigation');
    if((await page.locator('body').innerText()).includes('Ative o raciocínio no chat'))throw new Error('Removed message is still visible');
    if(visit===0){await page.getByRole('button',{name:'Novo chat',exact:true}).click();await page.locator('button.family-trigger').waitFor({state:'hidden'});}
    if(visit===1)await page.reload();
   }
   let load;
   await page.route('**/api/native/operations',async route=>{load=route.request().postDataJSON();await route.fulfill({status:200,contentType:'application/json',body:JSON.stringify({id:'gui-proof',state:'done',kind:'load',summary:'UI check'})});});
   const loop=page.getByRole('combobox',{name:/Loop/i});await loop.click();
   console.log('LOOP OPTIONS',await page.getByRole('option').allTextContents());
   await page.getByRole('option',{name:'1 passagem',exact:true}).click();
   await page.getByRole('button',{name:'Carregar modelo',exact:true}).click();
   if(load?.args?.values?.q4_loop!=='on'||load?.args?.values?.drafting!=='dflash2')throw new Error('Load did not carry the selected Qwen4 modes');
   await page.locator('button.family-trigger').click();await page.getByRole('menuitemradio',{name:/Qwen3.8-Flash-Next/}).click();
   await page.waitForTimeout(600);await page.getByRole('combobox',{name:/Loop/i}).click();
   await page.getByRole('option',{name:'2 passagens',exact:true}).click();
   const flashDraft=page.getByRole('combobox',{name:'Previsão',exact:true});
   if(!(await flashDraft.innerText()).includes('DFlash2'))throw new Error('Flash Loop did not select a compatible drafter');
   await page.getByRole('button',{name:'Carregar modelo',exact:true}).click();
   if(load?.args?.values?.flash_loop!=='twice'||load?.args?.values?.drafting!=='dflash2')throw new Error('Load did not carry the selected Flash Next modes');
   await page.screenshot({path:join(work,'gui.png'),fullPage:true});
   console.log('PASS: saved controls survive SPA navigation and reload; both model families submit extra-pass choices');
   if(errors.length)throw new Error(errors.join('\n'));
  } finally {await browser.close();}

} finally {
  try { await fetch(base + '/api/control/shutdown', { method: 'POST', headers: { 'x-strata-shutdown': token } }); } catch {}
  await Promise.race([new Promise(r => host.once('exit', r)), new Promise(r => setTimeout(r, 15000))]);
  if (host.exitCode === null) host.kill('SIGTERM');
  await log.close();
}
