import { tr } from '../lib/i18n';
import { useState } from 'react';
import { Btn, ErrorNotice, Icon } from './ui';
import { changeModelDirectory, lifecycleStatus, useStore } from '../lib/store';
import { useNative } from '../lib/native';
import { ModelsFolderCard } from './ModelsFolderDialog';

export function SettingsStorage() {
    const state = useStore(s => s);
    const native = useNative();
    const [editing, setEditing] = useState(false), [directory, setDirectory] = useState('');
    const [directoryPending, setDirectoryPending] = useState(false), [directoryError, setDirectoryError] = useState(''), [notice, setNotice] = useState('');
    const library = state.library;
    const lifecycle = lifecycleStatus(state);
    const currentDirectory = library?.disk.modelsDir ?? '';
    const loadedCount = (state.runtime?.instances.length ?? (library?.loaded ? 1 : 0)) + (native?.instances.length ?? 0);
    const directoryBlocked = !!native?.jobs.some(j => j.state === 'running') || !lifecycle.allowed || !!library?.downloads.active || !!state.imageModels?.variants.some(v => v.state === 'downloading') || !!library?.variants.some(v => v.state === 'loading');
    const changing = editing && directory.trim() !== currentDirectory;
    async function saveDirectory(path: string) {
        setDirectoryPending(true);
        setDirectoryError('');
        setNotice('');
        try {
            const result = await changeModelDirectory(path, path.trim() !== currentDirectory);   // checking the same folder unloads nothing
            const count = result.library.variants.filter(v => ['installed', 'loaded'].includes(v.state)).length + result.imageModels.variants.filter(v => v.state === 'installed').length;
            setEditing(false);
            setNotice(`${count} ${count === 1 ? 'version' : 'versions'} found${result.library.mode === 'simulated' ? ' in this example library' : ''}. Future downloads will use this folder.`);
        }
        catch (e) {
            setDirectoryError((e as Error).message);
        }
        finally {
            setDirectoryPending(false);
        }
    }
    const downloading = !!native?.jobs.some(j => j.state === 'running' && j.kind !== 'models-move') || !!library?.downloads.active || !!state.imageModels?.variants.some(v => v.state === 'downloading');
    const hasNativeFolderCard = !!(native?.available && native.downloadDirectory);
    return <>
    {hasNativeFolderCard ? <ModelsFolderCard blocked={downloading}/> : null}
    {!hasNativeFolderCard ? <section className="storage-directory" aria-labelledby="storage-directory-title">
      <div className="storage-directory__heading"><span><Icon name="folder" size={18}/><strong id="storage-directory-title">{tr("Model directory")}</strong></span><Btn size="sm" disabled={!currentDirectory || directoryPending} onClick={() => { setDirectory(currentDirectory); setEditing(!editing); setDirectoryError(''); setNotice(''); }}>{tr(editing ? 'Cancel' : 'Change directory')}</Btn></div>
      <p className="small muted">{tr("Your models are saved here. Use an existing folder to reuse supported downloads.")}</p>
      <code className="storage-directory__path">{currentDirectory || tr('Reading model directory…')}</code>
      {tr(editing ? <form className="storage-directory__edit" onSubmit={e => {
                e.preventDefault();
                if (!directoryBlocked && directory.trim())
                    void saveDirectory(directory);
            }}>
        <label htmlFor="model-directory-path" className="small">{tr("Directory path")}</label>
        <input id="model-directory-path" className="st-input" value={directory} onChange={e => { setDirectory(e.target.value); setDirectoryError(''); }} autoFocus disabled={directoryPending} placeholder={tr("Full path to an existing folder")} spellCheck={false}/>
        <p className="small muted">{tr("Existing files stay where they are. PolyStrata checks this folder for supported GGUF files.")}</p>
        {tr(changing && loadedCount > 0 ? <p className="small">{tr(loadedCount === 1 ? 'The loaded model will be unloaded.' : `All ${loadedCount} loaded models will be unloaded.`)}{tr(" Load a model again after switching.")}</p> : null)}
        <div className="row"><Btn variant="primary" type="submit" disabled={directoryPending || directoryBlocked || !directory.trim()}>{tr(directoryPending ? 'Checking files…' : changing && loadedCount > 0 ? 'Unload and change directory' : changing ? 'Use this directory' : 'Check folder')}</Btn></div>
      </form> : <Btn size="sm" icon="refresh" disabled={directoryPending || directoryBlocked || !currentDirectory} onClick={() => void saveDirectory(currentDirectory)}>{tr(directoryPending ? 'Checking files…' : 'Check folder')}</Btn>)}
      {tr(directoryBlocked && !directoryPending ? <p className="small muted">{tr(!lifecycle.allowed ? lifecycle.reason : 'Finish or cancel downloads and loading to change the directory.')}</p> : null)}
      {tr(state.setup?.app.modelsDirNotice && !notice ? <p className="small storage-directory__notice" role="status"><Icon name="info" size={15}/>{tr(state.setup.app.modelsDirNotice)}</p> : null)}
      {tr(notice ? <p className="small storage-directory__notice" role="status"><Icon name="check" size={15}/>{tr(notice)}</p> : null)}
      {tr(directoryError ? <ErrorNotice message={directoryError}/> : null)}
    </section> : null}
  </>;
}
