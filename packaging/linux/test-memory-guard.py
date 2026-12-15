import os,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='polystrata-memory-guard-') as temp:
 p=Path(temp);sysfs=p/'pci';sysfs.mkdir()
 fake=p/'fake.c';fake.write_text('''#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
size_t f,t; char *pci;
void configure(char **args){f=strtoull(args[1],0,10);t=strtoull(args[2],0,10);pci=args[3];}
int hipGetDevice(int *out){*out=1;return 0;}
int hipDeviceGetPCIBusId(char *out,int size,int device){if(device!=1)return 1;snprintf(out,size,"%s",pci);return 0;}
int hipMemGetInfo(size_t *free,size_t *total){*free=f;*total=t;return 0;}
''')
 probe=p/'probe.c';probe.write_text('''#include <stddef.h>
#include <stdio.h>
extern void configure(char **);
extern int hipMemGetInfo(size_t *,size_t *);
int main(int n,char **args){if(n!=4)return 2;configure(args);size_t f,t;int r=hipMemGetInfo(&f,&t);printf("%d %zu %zu\\n",r,f,t);return r;}
''')
 def cc(*args):subprocess.run(['cc',*map(str,args)],check=True)
 cc('-shared','-fPIC',fake,'-o',p/'libfake.so')
 cc('-shared','-fPIC','-O2','-Wall','-Wextra','-Werror',f'-DPOLYSTRATA_SYSFS_ROOT="{sysfs}"',root/'polystrata-memory-guard.c','-o',p/'guard.so','-ldl','-pthread')
 cc(probe,'-L'+str(p),'-lfake','-Wl,-rpath,'+str(p),'-o',p/'probe')
 env={**os.environ,'LD_PRELOAD':str(p/'guard.so')}
 def check(f,t,pci,total,used,want):
  d=sysfs/pci;d.mkdir(exist_ok=True)
  for key,value in [('total',total),('used',used)]:
   q=d/('mem_info_vram_'+key)
   if value is not None:q.write_text(str(value))
   else:q.unlink(missing_ok=True)
  result=subprocess.check_output([str(p/'probe'),str(f),str(t),pci],env=env,text=True).strip()
  assert result==f'0 {want} {t}',(result,want)
 # Card-wide use is accounted for, including an ordinal remapped to PCI device 04.
 check(16000,24000,'0000:04:00.0',24000,10000,14000)
 # An already-conservative runtime is never made more optimistic.
 check(1000,24000,'0000:04:00.0',24000,10000,1000)
 check(16000,24000,'0000:04:00.0',24000,24000,0)
 check(16000,24000,'0000:04:00.0',24000,25000,0)
 # Missing or invalid counters, malformed PCI addresses, and UMA carve-outs fall back.
 check(16000,24000,'0000:04:00.0',24000,None,16000)
 check(16000,24000,'0000:04:00.0',24000,'bad',16000)
 check(16000,128000,'0000:04:00.0',4000,3000,16000)
 check(16000,24000,'invalid',24000,10000,16000)
 env['POLYSTRATA_HIP_WORKSPACE_MIB']='1'
 check(16<<20,24<<20,'0000:04:00.0',24<<20,10<<20,13<<20)
 # Drivers that already deduct a desktop reserve (e.g. Slate) still keep workspace headroom.
 check(12<<20,24<<20,'0000:04:00.0',24<<20,10<<20,11<<20)
 check(1<<19,24<<20,'0000:04:00.0',24<<20,10<<20,0)
 check(16<<20,24<<20,'0000:04:00.0',24<<20,24<<20,0)
 print('PASS: 12 native HIP memory accounting cases')
