import { hubChoices, type Budget, type FileSet, type Check } from '../lib/hub-fit';
import { useMonitorRefresh, useReadings } from './PcComputer';
import { type ReactNode, useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { sizeGb } from '../lib/format';
import { nativeAction, refreshNative, useNative, type NativeJob, type NativeState } from '../lib/native';
import { type CatalogModel } from '../lib/native-catalog';
import { versionName } from './VersionPicker';
import { Btn, ErrorNotice, Icon, Seg, Select } from './ui';

type Page = 'installed' | 'hub' | 'catalog';
type Repo = {id:string; downloads:number};
type Listing = {repo:string; revision:string; files:FileSet[]};
type Search = Listing | {results:Repo[]};
type Install = (args:{repo:string; revision:string; path:string} | {family:string; model:string}) => void;
const reason = (e:unknown) => e instanceof Error ? e.message : String(e);
type Hardware = Pick<Budget,'ramGb'|'vramGb'> & {vramAllGb?:number};

type HubTransfer = NativeState['hubTransfer'];

function Hub({disabled,install,token,catalog,budget,transfer}:{disabled:boolean; install:Install; token:string;catalog:CatalogModel[];budget:Budget;transfer?:HubTransfer}) {
    const [query,setQuery] = useState('');
    const [results,setResults] = useState<Repo[]>();
    const [listing,setListing] = useState<Listing>();
    const [error,setError] = useState('');
    const [searching,setSearching] = useState(false);
    const [checks,setChecks] = useState<Record<string,Check>>({});
    const [attempt,retry]=useState(0);
    useEffect(()=>{
        if (!listing) return;
        let index=0,closed=false;
        const {repo,revision,files}=listing;
        async function work(){
            while(!closed && index<files.length){
                const {path}=files[index++];
                try {
                    const data=await api.post<Check>('/api/native/hub/check',{repo,revision,path,token});
                    if(!closed)setChecks(prev=>({...prev,[path]:data}));
                } catch(e) {
                    if(!closed){
                        setChecks(prev=>({...prev,[path]:{status:'error'}}));
                        setError(reason(e));
                    }
                }
            }
        }
        for(let i=0;i<3;i++)void work();
        return ()=>{closed=true;};
    },[listing,attempt]);
    async function search(repo?:string) {
        if (searching) return;
        setSearching(true);setError('');setListing(undefined);setChecks({});
        if (!repo) setResults(undefined);
        try {
            if (repo) {
                const data = await api.post<Listing>('/api/native/hub/files',{repo,token});
                setListing({...data,repo});
            } else {
                const data = await api.post<Search>('/api/native/hub/search',{query:query.trim(),token});
                if ('results' in data) setResults(data.results);
                else setListing(data);
            }
        } catch (e) { setError(reason(e)); }
        finally { setSearching(false); }
    }
    const hint = tr('Search GGUF models or paste a Hugging Face repository URL');
    const rows=hubChoices(listing?.files??[],checks,catalog,budget);
    const done=rows.every(row=>row.info);
    const pick=done && rows.find(row=>row.recommended);
    return <>
        <form className="hub-search" onSubmit={e=>{e.preventDefault();if(query.trim())void search();}}>
            <label><Icon name="search" size={18}/><input type="search" aria-label={hint} placeholder={hint}
                disabled={searching} value={query} onChange={e=>setQuery(e.target.value)}/></label>
            <Btn variant="primary" disabled={searching || !query.trim()} type="submit">{tr('Search')}</Btn>
        </form>
        {error && <ErrorNotice message={tr(error)} onDismiss={()=>setError('')} action={listing?tr('Retry'):undefined}
            onRetry={listing?()=>{setError('');setChecks({});retry(n=>n+1);}:undefined}/>}
        {searching ? <p role="status">{tr('Loading…')}</p> : listing ? <>
            <div className="manager-heading">
                <strong dir="auto">{listing.repo}</strong>
                {results && <Btn size="sm" variant="ghost" onClick={()=>setListing(undefined)}>{tr('Back')}</Btn>}
            </div>
            {listing.files.length > 0 ? <>
                {!done && <progress className="hub-bar" aria-label={tr('Checking…')} value={Object.keys(checks).length} max={rows.length}/>}
                {pick && <button type="button" className="hub-jump" onClick={()=>document.querySelector<HTMLElement>('.hub-choice[data-pick]')?.focus()}>
                    <Icon name="check" size={16}/>{tr('Recommended')} · {pick.file.name.split('/').pop()}<Icon name="chevron" size={14}/>
                </button>}
                {rows.map(({file,info,fit,spill,diskShort,disk,blocked,recommended,context,installed})=>{
                    const status=!info?tr('Checking…'):info.status==='verified'?tr('Verified build'):info.status==='likely'?tr('Likely compatible'):
                        info.status==='unsupported'?tr('Unsupported'):info.status==='companion'?tr('Needs companion files'):tr('Compatibility unknown');
                    const isActive=!!transfer && transfer.repo===listing.repo && transfer.path===file.path;
                    const isQueued=!!transfer?.queue?.some(q=>q.repo===listing.repo && q.path===file.path);
                    const btnDisabled=disabled || blocked || isActive || isQueued;
                    const btnLabel=isActive?tr('Downloading…'):isQueued?tr('Queued'):tr('Download');
                    const btnTitle=installed?tr('Installed'):diskShort?tr('Not enough free disk space.'):blocked?status:undefined;
                    return <div className="manager-row hub-choice" tabIndex={-1} key={file.path} data-pick={done && recommended || undefined}>
                        <span><b dir="auto">{file.name}</b>
                            <small>{sizeGb(file.bytes/1e9)}{file.count > 1 && <> · {tr('Files')} × {file.count}</>}
                                {!!info?.projectorBytes && <> + {sizeGb(info.projectorBytes/1e9)} ({tr('Vision projector')})</>}
                                {disk>file.bytes && <> · {tr('Disk space')} ≈ {sizeGb(disk/1e9)}</>}
                            </small>
                            {!blocked && fit?.known && <small>{context/1024}K · VRAM ≈ {sizeGb(fit.vramUseGb)} · RAM ≈ {sizeGb(fit.ramUseGb)}
                                {spill && <em>{tr('May use disk')}</em>}</small>}
                        </span>
                        <div className="hub-verdict">{done && recommended && <strong><Icon name="check" size={14}/>{tr('Recommended')}</strong>}
                            <small>{installed?tr('Installed'):diskShort?tr('Not enough free disk space.'):status}</small></div>
                        <Btn icon="download" size="sm" disabled={btnDisabled} title={btnTitle} onClick={()=>install({repo:listing.repo,revision:listing.revision,path:file.path})}>{btnLabel}</Btn>
                    </div>;
                })}
            </> : <p role="status">{tr('No complete GGUF or .strata models found.')}</p>}
        </> : results ? results.length ? results.map(repo=>
            <button key={repo.id} type="button" className="manager-row" onClick={()=>void search(repo.id)}>
                <Icon name="models" size={17}/><span dir="auto">{repo.id}</span>
                <small><Icon name="download" size={14}/>{repo.downloads.toLocaleString()}</small><Icon name="chevron" size={14}/>
            </button>) : <p role="status">{tr('No results')}</p> : null}
    </>;
}

function CatalogRow({family,disabled,install}:{family:CatalogModel; disabled:boolean; install:Install}) {
    const [id,setId] = useState('');
    const choice = family.sizes.find(v=>v.id === id) ?? family.sizes[0];
    if (!choice) return null;
    return <div className="manager-row catalog-row">
        <span>{tr(family.title)}{choice.download_gb ? <small>{sizeGb(choice.download_gb)}</small> : null}</span>
        <Select ariaLabel={tr('Version')} value={choice.id} onChange={setId}
            options={family.sizes.map(v=>({value:v.id,label:versionName(v)}))}/>
        <Btn size="sm" icon="download" disabled={disabled || choice.needsNewerEngine}
            onClick={()=>install({family:choice.sourceFamily,model:choice.model})}>{tr('Download')}</Btn>
    </div>;
}

export function ModelManager({catalog, ready, children, onImport, progress, memory, profile, driverReserve}:{
    catalog:CatalogModel[]; ready:Set<string>; children:ReactNode; onImport:()=>void; progress:ReactNode;
    memory:Hardware;profile:Budget['profile'];driverReserve:boolean;
}) {
    const native = useNative();
    useMonitorRefresh();
    const live=useReadings(memory);
    const transfer=native?.hubTransfer;
    const [page,setPage] = useState<Page>();
    const current = page ?? (ready.size && !transfer ? 'installed' : 'hub');
    const [error,setError] = useState('');
    const [pending,setPending] = useState(false);
    const [dismissed,setDismissed] = useState('');
    const [token,setToken] = useState('');
    const last = native?.jobs.filter(j=>j.library).at(-1);
    const running = !!native?.instances.length;
    const disabled = pending || !native?.available;
    const busy=!!native?.jobs.some(j=>j.state==='running');
    const budget={...memory,...live,profile,driverReserve,installed:native?.installed?.models,ramReserve:native?.ramReserveGiB,disk:native?.downloadFreeBytes};
    async function perform(fn:()=>Promise<unknown>) {
        if(pending)return;
        setError('');setPending(true);
        try {await fn();await refreshNative();}
        catch(e){setError(reason(e));}
        finally {setPending(false);}
    }
    const install:Install = args=>{
        if(disabled)return;
        if(last)setDismissed(last.id);
        void perform(()=> 'repo' in args ?
          api.post('/api/native/operations',{kind:'hub-install',args:{...args,token}}) :
          nativeAction<NativeJob>('operations',{kind:'catalog-install',args}));
    };
    function control(action:'resume'|'pause'|'discard'){
        void perform(()=>api.post('/api/native/hub/'+action,{id:transfer?.id,...(action==='resume'?{token}:{})}));
    }
    const available = catalog.map(f=>({...f,sizes:f.sizes.filter(s=>!s.custom && s.offered!==false && !ready.has(s.id))})).filter(f=>f.sizes.length);
    return <div className="main__body studio-body">
      <div className="studio-wrap model-manager">
        <div className="manager-heading">
            <h1>{tr('Manage models')}</h1>
            <Btn icon="folder" size="sm" onClick={onImport}>{tr('Use local model files (.strata or .gguf)…')}</Btn>
        </div>
        <Seg<Page> value={current} ariaLabel={tr('Manage models')} onChange={setPage} options={[
            {value:'installed',label:tr('Installed models')},{value:'hub',label:'Hugging Face'},{value:'catalog',label:tr('Catalog')}
        ]}/>
        {progress}
        {transfer && <section className="hub-transfer">
            <div className="manager-heading">
              <strong>{transfer.phase==='paused'?tr('Paused'):transfer.phase==='waiting'?tr('Setup starts when the engine is idle.'):
                  transfer.phase==='checking'?tr('Checking…'):tr('Downloading your model…')}</strong>
              <div>{transfer.phase==='paused' ? <>
                <Btn size="sm" onClick={()=>control('resume')} disabled={pending || (transfer.restricted && !token)}>{tr('Resume')}</Btn>
                <Btn variant="danger" size="sm" onClick={()=>control('discard')} disabled={pending}>{tr('Discard')}</Btn>
              </> : <Btn size="sm" onClick={()=>control('pause')} disabled={pending}>{tr('Pause')}</Btn>}</div>
            </div>
            <small>{transfer.repo} · {transfer.file || transfer.path}</small>
            {!!transfer.total && <>
                <progress className="hub-bar" max={transfer.total} value={transfer.bytes} aria-label={tr('Download')}/>
                <small>{sizeGb(transfer.bytes/1e9)} / {sizeGb(transfer.total/1e9)} · {Math.floor(100*transfer.bytes/transfer.total)}%</small>
            </>}
            {transfer.error && <ErrorNotice message={tr(transfer.error)}/>}
            {!!transfer.queue?.length && <div className="hub-queue">
                {transfer.queue.map(item=><div className="hub-queue-row" key={item.id}>
                    <small>{tr('Queued · {0}', [item.path.split('/').pop() || item.path])} · {item.repo}</small>
                    <Btn size="sm" variant="ghost" disabled={pending} onClick={()=>void perform(()=>api.post('/api/native/hub/dequeue',{id:item.id}))}>{tr('Remove')}</Btn>
                </div>)}
            </div>}
        </section>}
        {last && last.id!==dismissed && last.state==='error' && <ErrorNotice message={tr(last.error ?? last.summary)} onDismiss={()=>setDismissed(last.id)}/>}
        {last?.state==='done' && last.id!==dismissed && current!=='installed' &&
            <Btn icon="check" onClick={()=>{setPage('installed');setDismissed(last.id);}}>{tr('Downloaded')} · {tr('Manage models')}</Btn>}
        {error && <ErrorNotice message={tr(error)} onDismiss={()=>setError('')}/>}
        {running && current==='catalog' && <p role="status">{tr('Unload running models before installing.')}</p>}
        <div hidden={current!=='hub' && !(transfer?.restricted && transfer.phase==='paused')}>
            <details className="hub-auth" open={transfer?.restricted && transfer.phase==='paused' || undefined}>
                <summary>{tr('Private or gated repositories')}</summary>
                <label>{tr('Hugging Face read token')}
                  <input type="password" autoComplete="off" spellCheck={false} className="st-input" value={token}
                    onChange={e=>setToken(e.target.value.trim())} placeholder="hf_…"/>
                </label>
                <small>{tr('Only used for this session. Gated models require access on Hugging Face.')}</small>
            </details>
        </div>
        <div hidden={current!=='hub'}><Hub token={token} budget={budget} catalog={catalog} install={install} disabled={disabled} transfer={transfer}/></div>
        {current==='catalog' && <div>{available.length ? available.map(f=><CatalogRow key={f.family} family={f} disabled={disabled || running || busy} install={install}/>) : <p>{tr('No results')}</p>}</div>}
        {current==='installed' && children}
      </div>
    </div>;
}
