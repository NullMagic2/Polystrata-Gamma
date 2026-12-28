import { tr } from './i18n';

const GiB = 2**30;
type Model = {contextWindow?:number; context?:number; contextMode?:string; engramBytes?:number};
const gib = (bytes:number) => (bytes/GiB).toLocaleString(undefined,{maximumFractionDigits:2})+' GiB';
const tokens = (n:number) => n%1024 === 0 ? (n/1024)+'K' : n.toLocaleString();

export function contextSizes(base:number[], maximum?:number) {
    if (!maximum) return base;
    return [...new Set([...base,393216,524288,1048576,2097152,4194304,maximum])]
        .filter(n=>n>0 && n<=maximum).sort((a,b)=>a-b);
}

export function offloadOptions(field:'context_io'|'engram_io', choices?:readonly string[], model?:Model, context=model?.context ?? 0) {
    const options = [{value:'auto', label:tr("Model default")}];
    if (field === 'context_io') {
        options.push({value:'gpu',label:tr("GPU only")});
        const min = model?.contextWindow ?? 0;
        const buckets = new Map<number,string>();
        for (const pct of [25,50,75]) {
            const gpu = Math.ceil(context*(100-pct)/100/256)*256;
            if (gpu >= min && gpu < context) buckets.set(gpu,'ram'+pct);
        }
        if (context>32768 && min<=32768) buckets.set(32768,'ram32');
        if (min && min<context) buckets.set(min,'max');
        for (const [gpu,value] of [...buckets].sort(([a],[b])=>b-a)) {
            options.push({value,label:tokens(context-gpu)+' RAM · '+tokens(gpu)+' GPU'});
        }
        if (model?.contextMode==='ram') options.push({value:'ram',label:'GPU + RAM'});
        return options;
    }
    const total = model?.engramBytes;
    const allow = choices ?? ['direct','mmap'];
    if (allow.includes('mmap')) options.push({value:'mmap',label:tr("System managed")});
    if (total) for (const value of allow) {
        if (!value.startsWith('ssd')) continue;
        const bytes=Number(value.slice(3))*GiB;
        if (bytes<total) options.push({value,label:gib(bytes)+' SSD · '+gib(total-bytes)+' RAM'});
    }
    if (allow.includes('direct')) options.push({value:'direct',label:total ? tr("All")+' · '+gib(total)+' SSD' : tr("Read from SSD")});
    return options;
}
