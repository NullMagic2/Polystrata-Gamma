import { tr } from '../lib/i18n';
import { useState } from 'react';
import { Btn, ErrorNotice, Icon, Select } from './ui';
import type { ImageModelChoice, ImageModelLibrary } from '../lib/types';
import {
    applyImageModel,
    cancelImageModel,
    configureImageEngine,
    deleteImageModel,
    generateImage,
    importImageModel,
    installImageModel,
    revealImageModel,
    selectImageModel,
} from '../lib/store';

export function RunImageModel({ library, disabled, onChange }: {
    library: ImageModelLibrary | null;
    disabled: boolean;
    onChange: () => void;
}) {
    const [pending, setPending] = useState(false);
    const [error, setError] = useState('');
    const [importOpen, setImportOpen] = useState(false);
    const [engineOpen, setEngineOpen] = useState(false);
    const [importPath, setImportPath] = useState('');
    const [importFamily, setImportFamily] = useState('flux-3');
    const [importLabel, setImportLabel] = useState('');
    const [importVae, setImportVae] = useState('');
    const [importTextEncoder, setImportTextEncoder] = useState('');
    const [importClipL, setImportClipL] = useState('');
    const [enginePath, setEnginePath] = useState(library?.engine?.configuredPath ?? '');
    const [apiUrl, setApiUrl] = useState(library?.engine?.configuredApiUrl ?? '');
    const [prompt, setPrompt] = useState('');
    const [generating, setGenerating] = useState(false);
    const [previewUrl, setPreviewUrl] = useState('');

    const version = library?.variants.find(v => v.id === library.selected);
    const downloading = library?.variants.find(v => v.state === 'downloading');
    const isApplied = !!version && library?.applied === version.id;

    async function perform(action: () => Promise<void>) {
        setPending(true);
        setError('');
        try {
            await action();
        }
        catch (reason) {
            setError(reason instanceof Error ? reason.message : String(reason));
        }
        finally {
            setPending(false);
        }
    }

    async function handleImport() {
        await perform(async () => {
            await importImageModel({
                path: importPath.trim(),
                familyId: importFamily,
                label: importLabel.trim() || undefined,
                vae: importVae.trim() || undefined,
                textEncoder: importTextEncoder.trim() || undefined,
                clipL: importClipL.trim() || undefined,
            });
            setImportOpen(false);
            setImportPath('');
            setImportLabel('');
            setImportVae('');
            setImportTextEncoder('');
            setImportClipL('');
            onChange();
        });
    }

    async function handleGenerate() {
        if (!prompt.trim()) return;
        setGenerating(true);
        setError('');
        try {
            const res = await generateImage({
                prompt: prompt.trim(),
                model: version?.id,
            });
            setPreviewUrl(`${res.url}?t=${Date.now()}`);
        }
        catch (reason) {
            setError(reason instanceof Error ? reason.message : String(reason));
        }
        finally {
            setGenerating(false);
        }
    }

    const activeSourceUrl = version?.sourceUrl || library?.sourceUrl || 'https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF';
    const activeFamilyLabel = version?.family || library?.family || 'FLUX.3 & Qwen-Image 2.1';

    return <div className="run-image-model">
    <div className="run-image-model__choice">
      <div className="run-image-model__label">
        <Icon name="image" size={18}/>
        <span>
          <strong>{tr("Image model ")}<small>{tr("Optional")}</small></strong>
          {activeSourceUrl
            ? <a href={activeSourceUrl} target="_blank" rel="noreferrer">{activeFamilyLabel}</a>
            : <span>{activeFamilyLabel}</span>}
        </span>
      </div>
      <Select<ImageModelChoice>
        ariaLabel={tr("Image model version")}
        value={library?.selected ?? 'off'}
        disabled={disabled || pending || !!downloading || !library}
        menuWidth={280}
        menuSize="comfortable"
        options={[
            { value: 'off', label: tr('Off') },
            ...(library?.variants.map(v => ({
                value: v.id,
                label: `${v.label} · ${v.downloadGb.toFixed(1)} GB`,
                title: `${v.quant}${v.custom ? ' · Local' : v.state === 'installed' ? ' · Downloaded' : ''}`,
            })) ?? []),
        ]}
        onChange={choice => { onChange(); void perform(() => selectImageModel(choice)); }}
      />
    </div>

    <div className="run-image-model__action" style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', marginTop: 8 }}>
      <Btn size="sm" variant="secondary" icon="plus" disabled={disabled || pending} onClick={() => setImportOpen(v => !v)}>
        {tr("Load local image model…")}
      </Btn>
      <Btn size="sm" variant="ghost" icon="settings" disabled={disabled || pending} onClick={() => setEngineOpen(v => !v)}>
        {tr("Image runner")}
        {library?.engine?.kind && library.engine.kind !== 'none' ? ` (${library.engine.kind})` : ''}
      </Btn>
    </div>

    {importOpen ? <div className="st-card" style={{ marginTop: 10, padding: 12, display: 'grid', gap: 8 }}>
      <strong className="small">{tr("Import local FLUX.3, Qwen-Image 2.1, or diffusion weights (.gguf / .safetensors)")}</strong>
      <div style={{ display: 'grid', gap: 6, gridTemplateColumns: '1fr auto' }}>
        <input className="st-input" value={importPath} placeholder="/path/to/flux3-dev-Q4_K_M.gguf or qwen-image-2.1.gguf" onChange={e => setImportPath(e.target.value)}/>
        <Select
          ariaLabel={tr("Image model family")}
          value={importFamily}
          options={[
              { value: 'flux-3', label: 'FLUX.3' },
              { value: 'qwen-image-2.1', label: 'Qwen-Image 2.1' },
              { value: 'flux-1-schnell', label: 'FLUX.1' },
              { value: 'sd3', label: 'SD 3.5' },
              { value: 'sdxl', label: 'SDXL' },
              { value: 'custom', label: 'Custom' },
          ]}
          onChange={v => setImportFamily(String(v))}
        />
      </div>
      <input className="st-input" value={importLabel} placeholder={tr("Display name (optional)")} onChange={e => setImportLabel(e.target.value)}/>
      <input className="st-input" value={importVae} placeholder={tr("VAE path (optional, e.g. ae.safetensors)")} onChange={e => setImportVae(e.target.value)}/>
      <input className="st-input" value={importTextEncoder} placeholder={tr("Text encoder path (optional, e.g. t5xxl / qwen2.5-vl gguf)")} onChange={e => setImportTextEncoder(e.target.value)}/>
      <input className="st-input" value={importClipL} placeholder={tr("CLIP-L path (optional, for FLUX)")} onChange={e => setImportClipL(e.target.value)}/>
      <div style={{ display: 'flex', gap: 8 }}>
        <Btn size="sm" variant="primary" disabled={pending || !importPath.trim()} onClick={() => void handleImport()}>{tr("Add image model")}</Btn>
        <Btn size="sm" variant="ghost" onClick={() => setImportOpen(false)}>{tr("Cancel")}</Btn>
      </div>
    </div> : null}

    {engineOpen ? <div className="st-card" style={{ marginTop: 10, padding: 12, display: 'grid', gap: 8 }}>
      <strong className="small">{tr("Local image generation engine (sd-cli or OpenAI-compatible API)")}</strong>
      <small className="muted">
        {library?.engine?.kind === 'sd-cli'
          ? `Detected sd-cli: ${library.engine.path}`
          : library?.engine?.kind === 'openai-api'
          ? `Connected API: ${library.engine.apiUrl}`
          : tr("Auto-detects sd-cli (stable-diffusion.cpp) on PATH, or enter a local sd-cli path / OpenAI-compatible image server URL.")}
      </small>
      <input className="st-input" value={enginePath} placeholder="Path to sd-cli / sd-cli.exe (optional)" onChange={e => setEnginePath(e.target.value)}/>
      <input className="st-input" value={apiUrl} placeholder="Local image API base URL (optional, e.g. http://127.0.0.1:7860)" onChange={e => setApiUrl(e.target.value)}/>
      <div style={{ display: 'flex', gap: 8 }}>
        <Btn size="sm" variant="primary" disabled={pending} onClick={() => void perform(async () => { await configureImageEngine({ enginePath, apiUrl }); setEngineOpen(false); })}>{tr("Save")}</Btn>
        <Btn size="sm" variant="ghost" onClick={() => setEngineOpen(false)}>{tr("Close")}</Btn>
      </div>
    </div> : null}

    {downloading ? <div className="run-image-download" role="status" aria-live="polite">
      <div>
        <span>{tr(downloading.progress?.stage ?? 'Downloading')} {downloading.label} <b>{Math.floor(downloading.progress?.pct ?? 0)}%</b></span>
        <Btn size="sm" disabled={pending} onClick={() => void perform(() => cancelImageModel(downloading.id))}>{tr("Cancel")}</Btn>
      </div>
      <progress aria-label={tr("Image model download progress")} max={100} value={downloading.progress?.pct ?? 0}/>
    </div> : version ? <div className="run-image-model__action" style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', marginTop: 8 }}>
      <span className="run-image-model__status">
        {version.state === 'installed'
          ? <><Icon name="check" size={15}/> {isApplied ? tr('Loaded') : tr('Ready')} · {version.quant}{library?.generationAvailable ? '' : ` · ${tr('Set image runner to generate')}`}</>
          : tr('Download from Hugging Face or import local weights to use it.')}
      </span>
      {version.state !== 'installed' && !version.custom ? <Btn size="sm" icon="download" disabled={disabled || pending} onClick={() => void perform(() => installImageModel(version.id))}>
        {tr(version.state === 'error' ? 'Retry download' : `Download ${version.label}`)}
      </Btn> : null}
      {version.state === 'installed' && !isApplied ? <Btn size="sm" variant="primary" icon="play" disabled={disabled || pending} onClick={() => void perform(() => applyImageModel())}>
        {tr("Load image model")}
      </Btn> : null}
      {version.state === 'installed' ? <Btn size="sm" variant="ghost" icon="folder" title={tr("Show in folder")} aria-label={tr("Show in folder")} disabled={pending} onClick={() => void perform(() => revealImageModel(version.id))}/> : null}
      {version.state === 'installed' || version.custom ? <Btn size="sm" variant="danger" disabled={disabled || pending} onClick={() => void perform(() => deleteImageModel(version.id))}>
        {tr("Delete")}
      </Btn> : null}
    </div> : null}

    {version?.state === 'installed' ? <div style={{ marginTop: 10, display: 'grid', gap: 8 }}>
      <div style={{ display: 'flex', gap: 8 }}>
        <input
          className="st-input"
          style={{ flex: 1 }}
          value={prompt}
          placeholder={tr("Test prompt (e.g. a serene mountain lake at sunrise)…")}
          onChange={e => setPrompt(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && !generating) void handleGenerate(); }}
        />
        <Btn size="sm" variant="primary" icon="image" disabled={generating || !prompt.trim()} onClick={() => void handleGenerate()}>
          {tr(generating ? 'Generating…' : 'Generate')}
        </Btn>
      </div>
      {previewUrl ? <img src={previewUrl} alt={prompt} style={{ maxWidth: '100%', maxHeight: 320, borderRadius: 10, objectFit: 'contain' }}/> : null}
    </div> : null}

    {version?.error && !error ? <ErrorNotice message={version.error}/> : null}
    {error ? <ErrorNotice message={error}/> : null}
  </div>;
}
