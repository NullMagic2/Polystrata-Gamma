import {fitOn, reserveFit, versionFit} from './native-fit';
import type {CatalogModel} from './native-catalog';
import {qwen4WorkReserve} from '../../server/qwen4-work-policy.mjs';

export type FileSet = {name:string;path:string;bytes:number;count:number};
export type Check = {status:'verified'|'likely'|'unknown'|'unsupported'|'companion'|'error'; family?:string;model?:string;projectorBytes?:number;extra?:number};
export type Budget = {
    ramGb:number|null; vramGb:number; freeRamGb?:number|null; freeVramGb?:number|null;
    disk?:number|null; profile:'work'|'performance'; driverReserve:boolean;
    ramReserve?:number|null; gpuReserve?:number|null;
    installed?:readonly {model:string;ready?:boolean;ramReserveGiB?:number|null;vramReserveMiB?:number|null}[];
};

export function hubChoices(files:FileSet[], checks:Record<string,Check>, catalog:CatalogModel[], budget:Budget) {
    const sizes=catalog.flatMap(f=>f.sizes);
    const hardware={ram_gb:budget.ramGb,vram_gb:budget.vramGb};
    const available={ramGb:budget.freeRamGb??budget.ramGb,gpuGb:Math.min(budget.vramGb,budget.freeVramGb??budget.vramGb)};
    const rows=files.map(file=>{
        const info=checks[file.path] as Check|undefined;
        const v=info?.model ? sizes.find(s=>s.sourceFamily===info.family && s.model===info.model && !s.custom) : undefined;
        const existing=info?.status==='verified' && v ? budget.installed?.find(m=>m.model===v.id) : undefined;
        const installed=!!existing?.ready;
        const reserve=budget.driverReserve ? {ramGiB:0,gpuMiB:0} :
            qwen4WorkReserve(budget.profile,budget.ramGb,budget.vramGb,budget.ramReserve??existing?.ramReserveGiB,existing?.vramReserveMiB??budget.gpuReserve,budget.vramGb===0);
        const context=info?.family==='inkling-2-mini' || info?.family?.startsWith('nemochonk') || info?.family==='muse-glimmer' ? 32768 : 131072;
        const cache={context,kv:'int8',drafter:'off'};
        const approx={memory_gb:file.bytes/2**30+1};
        const fit=reserveFit(fitOn(v??approx,hardware,false,cache),available,reserve);
        const disk=file.bytes+(info?.projectorBytes??0)+(info?.extra??0);
        const diskShort=budget.disk!=null && disk>budget.disk;
        const spill=!!fit?.spillGb || !!v && versionFit(v,hardware,cache)==='ssd';
        const blocked=installed || !info || ['unsupported','companion','error'].includes(info.status) || diskShort;
        const eligible=!blocked && fit?.known && !spill && info?.status!=='unknown' &&
            (!v?.context_fit || v.context_fit.fixed_gb+context*v.context_fit.bytes_per_token/2**30<=available.gpuGb-reserve.gpuMiB/1024);
        // Prefer a confirmed engine build and a GPU-resident model. With CPU offload,
        // favor a balanced four-bit quantization, then the smaller download.
        const bits=Number(file.name.match(/(?:^|[-_.\/])(?:I?Q|BF|F)(\d+)/i)?.[1]);
        const score=(info?.status==='verified'?100:0)+(v?30:0)+(fit?.ramUseGb===0?20:0)-
            (bits?Math.abs(bits-(fit?.ramUseGb===0?6:4)):12);
        return {file,info,fit,spill,diskShort,disk,blocked,eligible,score,context,installed};
    });
    const recommended=rows.filter(r=>r.eligible).sort((a,b)=>b.score-a.score || a.file.bytes-b.file.bytes)[0];
    return rows.map(row=>({...row,recommended:row===recommended}));
}
