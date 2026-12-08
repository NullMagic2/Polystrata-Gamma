import json, os, queue, shlex, subprocess, sys, threading, time
from pathlib import Path
root=Path.cwd(); out=root/'work/dflash2-loop'; mode=sys.argv[1] if len(sys.argv)>1 else 'off'
sys.path.insert(0,str(root/'work/latest-control/tools'))
import strata_tokenizer as ST
vdir=Path('/home/x/Documentos/Strata/packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer')
vocab=json.loads((vdir/'vocab.json').read_text()); tokens=[None]*len(vocab)
for t,i in vocab.items():tokens[i]=t
tok=ST.Tokenizer(tokens,(vdir/'merges.txt').read_text().split('\n'),json.loads((vdir/'token_type.json').read_text()))
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  a=(p/'cmdline').read_bytes().split(b'\0')
  if Path(os.fsdecode(a[0])).name in ('strata','strata-poly','strata-q4-lite') and b'--serve' in a:raise RuntimeError('Another inference engine is running; will not start test')
 except (FileNotFoundError,PermissionError):pass
line=(root/'work/dflash2-port/bench-qwen4-35b-a3b-ud-iq4_xs-dflash2/engine.log').read_text().splitlines()[0]
args=shlex.split(line.split('engine started: ',1)[1]); exe=args.pop(0)
if mode=='off':
 for flag in ('--draft','--draft-model','--draft-tap','--draft-fallback','--draft-conf','--spec'):
  if flag in args:i=args.index(flag);del args[i:i+2]
 args+=['--spec','2']
args+=['--loop-adapter',str(out/'Qwen4-35B-A3B-Loop.safetensors'),'--loop-passes','2','--loop-coda','universal']
env=dict(os.environ,HIP_VISIBLE_DEVICES='0',STRATA_RAM_KEEP_GIB='32',STRATA_DF2_HEAD='n',STRATA_DF2_PRIO='1',LD_PRELOAD=str(root/'work/libpolystrata-memory-guard.so'),POLYSTRATA_HIP_WORKSPACE_MIB='1024')
# Match the installed memory guard policy; monitor both reserves during inference.
def memory():
 mem=Path('/proc/meminfo').read_text();ram=int(next(l.split()[1] for l in mem.splitlines() if l.startswith('MemAvailable:')))*1024/2**30
 d=Path('/sys/class/drm/card1/device');gpu=(int((d/'mem_info_vram_total').read_text())-int((d/'mem_info_vram_used').read_text()))/2**30
 return {'ram_free_gib':ram,'vram_free_gib':gpu}
print('Before:',memory(),flush=True)
log=(out/f'{mode}-fixed.log').open('w');wire=(out/f'{mode}-fixed.wire').open('w');p=subprocess.Popen([exe,*args],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,env=env);q=queue.Queue()
def read():
 for l in p.stdout:wire.write(l);wire.flush();q.put(l.strip())
 q.put(None)
threading.Thread(target=read,daemon=True).start()
def nextline(timeout=120):
 l=q.get(timeout=timeout)
 if l is None:raise RuntimeError(f'Engine exited ({p.poll()}); inspect {mode}.log')
 if l.startswith('ERR'):raise RuntimeError(l)
 return l
results=[]
try:
 while not nextline().startswith('READY'):pass
 print('READY',flush=True)
 def run(name,text,passes=2,ids=None):
  ids=ids or tok.encode('<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think>\n',parse_special=True)
  p.stdin.write('GEN 128 loop_passes=%d %s\n'%(passes,','.join(map(str,ids))));p.stdin.flush();generated=[]
  while True:
   l=nextline()
   if l.startswith('T '):generated.append(int(l.split()[1]))
   if l.startswith('DONE '):break
  m=memory();r={'name':name,'loop_passes':passes,'ids':ids,'tokens':generated,'text':tok.decode(generated),'done':l,'memory':m};results.append(r)
  (out/f'{mode}-fixed.json').write_text(json.dumps(results,indent=2));print(name,l,m,repr(r['text'][:180]),flush=True)
  if m['ram_free_gib']<32 or m['vram_free_gib']<6:raise RuntimeError('Custom memory reserve violated')
  return r
 a=run('reasoning','Calculate 17 * 23. Explain briefly.')
 run('code','Write a Python function that merges overlapping intervals.')
 run('long','Summarize these records: '+''.join(f'Warehouse {i}: {i%7} blue and {i%11} red boxes. ' for i in range(160)))
 follow=tok.encode('<|im_end|>\n<|im_start|>user\nNow calculate 19 * 29.<|im_end|>\n<|im_start|>assistant\n<think>\n',parse_special=True)
 run('resume','',ids=a['ids']+a['tokens']+follow)
 run('bypass','Calculate 17 * 23. Explain briefly.',passes=1)
 run('restore_loop','Calculate 17 * 23. Explain briefly.')
 print('PASS',flush=True)
finally:
 try:p.stdin.close();p.wait(timeout=15)
 except Exception:p.terminate();p.wait(timeout=15)
 log.close();wire.close()
