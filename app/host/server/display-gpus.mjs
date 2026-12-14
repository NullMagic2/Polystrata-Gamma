import {readdirSync, readFileSync, realpathSync} from 'node:fs';
import {join, basename} from 'node:path';

// DRM also lists display adapters that KFD never assigned a HIP ordinal.
// Keep them separate from all placement, role and memory calculations.
export function displayOnlyRadeons(root='/sys') {
  const drm=join(root,'class/drm'), nodes=join(root,'class/kfd/kfd/topology/nodes');
  const read=path=>readFileSync(path,'utf8').trim();
  const compute=new Set(), extra=[];
  try {
    for(const node of readdirSync(nodes).filter(n=>/^\d+$/.test(n))) {
      const props=read(join(nodes,node,'properties'));
      const minor=/^drm_render_minor\s+(\d+)$/m.exec(props)?.[1];
      if(minor && /^gfx_target_version\s+[1-9]/m.test(props)) compute.add('renderD'+minor);
    }
    if (!compute.size) return [];
    for(const render of readdirSync(drm).filter(n=>/^renderD\d+$/.test(n))) {
      if(compute.has(render)) continue;
      const dev=join(drm,render,'device');
      try {
        if(Number(read(join(dev,'vendor')))!==0x1002) continue;
        const id=read(join(dev,'device'));
        let name=Number(id)===0x15bf?'AMD Radeon 780M / 760M / 740M (gfx1103)':`AMD Radeon (${id})`;
        try {name=read(join(dev,'product_name'))||name;} catch {}
        extra.push({name,render,driver:basename(realpathSync(join(dev,'driver')))});
      } catch { /* hot unplug or incomplete sysfs node */ }
    }
  } catch { return []; }
  return extra;
}
