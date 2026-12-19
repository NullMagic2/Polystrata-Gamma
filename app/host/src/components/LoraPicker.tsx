import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { refreshNative, type LoraAdapterEntry, type LoraFolderState } from '../lib/native';
import { Btn, Icon, Select } from './ui';
import { VersionMemoryTooltip } from './VersionMemoryTooltip';

export const DEFAULT_LORA_SCALE = 0.85;
export const LORA_INFO = 'Choose a GGUF LoRA trained for this model. Supported engines apply the adapter in memory. Set scale to 0 to disable.';

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toLocaleString(localeTag(), {minimumFractionDigits: 1, maximumFractionDigits: 1})} GB`;
  return `${Math.max(1, Math.round(bytes / 1024 ** 2))} MB`;
}

function adapterLabel(entry: LoraAdapterEntry): string {
  if (entry.name === 'Abliteration adapter') return entry.name;
  const size = formatBytes(entry.sizeBytes);
  return size ? `${entry.name} (${size})` : entry.name;
}

export function LoraPicker({
  adapter,
  scale,
  lora,
  disabled = false,
  onAdapterChange,
  onScaleChange,
}: {
  adapter: string;
  scale: number;
  lora?: LoraFolderState | null;
  disabled?: boolean;
  onAdapterChange: (value: string) => void;
  onScaleChange: (value: number) => void;
}) {
  const folder = lora?.folder ?? '';
  const adapters = lora?.adapters ?? [];
  const [folderInput, setFolderInput] = useState(folder);
  const [busy, setBusy] = useState(false);
  const [folderError, setFolderError] = useState('');

  useEffect(() => {
    setFolderInput(folder);
  }, [folder]);

  const known = new Set(adapters.map(a => a.path));
  const options = [
    { value: 'off', label: tr('Off') },
    ...adapters.map(a => ({ value: a.path, label: adapterLabel(a) })),
    ...(adapter && adapter !== 'off' && !known.has(adapter)
      ? [{ value: adapter, label: adapter.split(/[\\/]/).pop()?.replace(/\.gguf$/i, '').replace(/[-_]+/g, ' ') || adapter }]
      : []),
  ];

  const activeAdapter = adapters.find(a => a.path === adapter) ?? null;
  const isOn = !!adapter && adapter !== 'off';
  const clampedScale = Number.isFinite(scale) ? Math.max(0, Math.min(2, Math.round(scale * 100) / 100)) : DEFAULT_LORA_SCALE;
  const scaleLabel = clampedScale.toLocaleString(localeTag(), { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  async function applyFolder(nextFolder: string | null) {
    setBusy(true);
    setFolderError('');
    try {
      await api.post<LoraFolderState>('/api/native/lora/folder', { folder: nextFolder });
      await refreshNative(true);
    } catch (e) {
      setFolderError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function browseFolder() {
    setBusy(true);
    setFolderError('');
    try {
      const res = await api.post<LoraFolderState & { cancelled?: boolean }>('/api/native/lora/folder', { pick: true });
      if (!res?.cancelled) {
        if (res?.folder) setFolderInput(res.folder);
        await refreshNative(true);
      }
    } catch (e) {
      setFolderError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function rescanFolder() {
    setBusy(true);
    setFolderError('');
    try {
      await api.get<LoraFolderState>('/api/native/lora');
      await refreshNative(true);
    } catch (e) {
      setFolderError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const folderDirty = folderInput.trim() !== folder.trim();

  return (
    <div className="native-lora-picker">
      <div className="native-choice__row native-lora-picker__top">
        <div className="native-choice__col">
          <span className="native-choice__label">
            {tr('LoRA adapter')} <LoraInfo />
          </span>
          <Select
            ariaLabel={tr('LoRA adapter')}
            value={isOn ? adapter : 'off'}
            disabled={disabled}
            options={options}
            onChange={v => onAdapterChange(String(v))}
          />
        </div>
        <div className="native-choice__col native-lora-scale">
          <span className="native-choice__label">
            {tr('LoRA scale')}
            <span className="native-lora-scale__badge">{scaleLabel}</span>
          </span>
          <div className="native-lora-scale__controls">
            <input
              type="range"
              min={0}
              max={2}
              step={0.05}
              aria-label={tr('LoRA scale')}
              disabled={disabled || !isOn}
              value={clampedScale}
              onChange={e => onScaleChange(Math.round(Number(e.target.value) * 100) / 100)}
            />
            <input
              type="number"
              className="st-input native-lora-scale__num"
              min={0}
              max={2}
              step={0.05}
              aria-label={tr('LoRA scale value')}
              disabled={disabled || !isOn}
              value={clampedScale}
              onChange={e => {
                const n = Number(e.target.value);
                if (Number.isFinite(n)) onScaleChange(Math.max(0, Math.min(2, Math.round(n * 100) / 100)));
              }}
            />
          </div>
        </div>
      </div>

      <div className="native-lora-folder">
        <span className="native-choice__label">{tr('LoRA adapter folder')}</span>
        <div className="native-lora-folder__row">
          <input
            type="text"
            className="st-input native-lora-folder__input"
            aria-label={tr('LoRA adapter folder')}
            placeholder={lora?.defaultFolder || tr('Full path')}
            disabled={disabled || busy}
            value={folderInput}
            onChange={e => { setFolderInput(e.target.value); setFolderError(''); }}
            onKeyDown={e => {
              if (e.key === 'Enter' && folderDirty && folderInput.trim()) void applyFolder(folderInput.trim());
            }}
          />
          {folderDirty ? (
            <Btn size="sm" variant="primary" disabled={disabled || busy || !folderInput.trim()} onClick={() => void applyFolder(folderInput.trim())}>
              {tr('Apply')}
            </Btn>
          ) : null}
          <Btn size="sm" variant="secondary" icon="folder" disabled={disabled || busy} onClick={() => void browseFolder()}>
            {tr('Browse…')}
          </Btn>
          <Btn size="sm" variant="ghost" disabled={disabled || busy} onClick={() => void rescanFolder()}>
            {tr('Refresh')}
          </Btn>
        </div>
        {folderError ? <p className="small inline-error native-lora-folder__note">{folderError}</p> : null}
        {!folderError && activeAdapter ? (
          <p className="xs muted native-lora-folder__note">
            {activeAdapter.name}
            {activeAdapter.sizeBytes ? ` · ${formatBytes(activeAdapter.sizeBytes)}` : ''}
            {activeAdapter.alpha ? ' · ' + tr('Alpha {0}', [activeAdapter.alpha.toLocaleString(localeTag())]) : ''}
            {' · ' + tr('Scale {0}', [scaleLabel])}
          </p>
        ) : !folderError && lora && !lora.exists ? (
          <p className="xs muted native-lora-folder__note">
            {tr('Folder does not exist yet. Place .gguf LoRA adapters inside it or choose another folder.')}
          </p>
        ) : !folderError && adapters.length === 0 ? (
          <p className="xs muted native-lora-folder__note">
            {tr('No .gguf LoRA adapters found in this folder.')}
          </p>
        ) : null}
      </div>
    </div>
  );
}

function LoraInfo() {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const close = () => setAnchor(null);
  return (
    <>
      <button
        type="button"
        className="native-info-icon"
        aria-label={tr(LORA_INFO)}
        aria-describedby={anchor ? 'native-lora-info' : undefined}
        onPointerEnter={e => setAnchor(e.currentTarget)}
        onPointerLeave={close}
        onFocus={e => setAnchor(e.currentTarget)}
        onBlur={close}
      >
        <Icon name="info" size={14} />
      </button>
      {anchor ? (
        <VersionMemoryTooltip
          id="native-lora-info"
          anchor={anchor}
          text={LORA_INFO}
          onClose={close}
          onEnter={() => setAnchor(anchor)}
          onLeave={close}
        />
      ) : null}
    </>
  );
}
