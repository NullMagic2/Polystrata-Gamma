import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { sizeGb } from '../lib/format';
import type { LocalModelFolder } from '../lib/types';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';

const fileSize = (bytes: number) =>
  bytes < 1024 ** 2
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : bytes < 1024 ** 3
      ? `${Math.round(bytes / 1024 ** 2)} MB`
      : sizeGb(bytes / 1024 ** 3);

/**
 * Interactive picker for selecting either a single `.gguf`/`.strata` model file
 * or a folder containing model files directly via `/api/local-models/browse`.
 */
export function LocalModelPathPicker({
  open,
  initialDirectory = '',
  onClose,
  onSelect,
}: {
  open: boolean;
  initialDirectory?: string;
  onClose: () => void;
  onSelect: (path: string) => void;
}) {
  const [folder, setFolder] = useState<LocalModelFolder | null>(null);
  const [path, setPath] = useState('');
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  async function browse(input: string) {
    setPending(true);
    setError('');
    try {
      const q = input.trim() ? `?directory=${encodeURIComponent(input.trim())}` : '';
      const next = await api.get<LocalModelFolder>(`/api/local-models/browse${q}`);
      setFolder(next);
      setPath(next.directory);
    } catch (e) {
      setPath(input);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }

  useEffect(() => {
    if (open) {
      setError('');
      void browse(initialDirectory);
    }
  }, [open, initialDirectory]);

  const pick = (chosen: string) => {
    onClose();
    onSelect(chosen);
  };

  return (
    <Dialog
      open={open}
      title={tr('Choose model')}
      className="local-model-dialog"
      onClose={() => {
        if (!pending) onClose();
      }}
      actions={
        <>
          <Btn disabled={pending} onClick={onClose}>
            {tr('Cancel')}
          </Btn>
          {folder?.directory ? (
            <Btn
              variant="primary"
              icon="folder"
              disabled={pending}
              onClick={() => pick(folder.directory)}
            >
              {tr('Use this folder')}
            </Btn>
          ) : null}
        </>
      }
    >
      <div className="local-model-browser">
        <p className="small muted">
          {tr(
            'Choose the model’s .strata or .gguf file. For a split .gguf model, choose any shard; PolyStrata finds the first and checks the full set.',
          )}
        </p>
        <form
          className="local-model-browser__path"
          onSubmit={e => {
            e.preventDefault();
            const trimmed = path.trim();
            if (!pending && trimmed) {
              if (/\.(gguf|strata)$/i.test(trimmed)) pick(trimmed);
              else void browse(trimmed);
            }
          }}
        >
          <input
            className="st-input"
            aria-label={tr('Model file or folder path')}
            placeholder={tr('Model file or folder path')}
            value={path}
            disabled={pending}
            onChange={e => setPath(e.target.value)}
          />
          <Btn type="submit" disabled={pending || !path.trim()}>
            {tr('Go')}
          </Btn>
        </form>
        <div className="local-model-browser__navigation">
          <div>
            {folder?.shortcuts.map(shortcut => (
              <Btn
                key={shortcut.path}
                size="sm"
                icon="folder"
                disabled={pending}
                onClick={() => void browse(shortcut.path)}
              >
                {tr(shortcut.name)}
              </Btn>
            ))}
          </div>
          <Btn
            size="sm"
            disabled={pending || !folder?.parent}
            onClick={() => folder?.parent && void browse(folder.parent)}
          >
            {tr('Up a folder')}
          </Btn>
        </div>
        <div
          className="local-model-browser__list"
          aria-label={tr('Local model files')}
          aria-busy={pending}
        >
          {pending ? (
            <p className="small muted" role="status">
              {tr('Reading files…')}
            </p>
          ) : folder?.entries.length ? (
            folder.entries.map(entry => (
              <button
                key={entry.path}
                type="button"
                className="local-model-file"
                aria-label={tr('{0} {1}', [
                  entry.kind === 'folder' ? tr('Open folder') : tr('Choose file'),
                  entry.name,
                ])}
                onClick={() => {
                  if (entry.kind === 'folder') void browse(entry.path);
                  else pick(entry.path);
                }}
              >
                <Icon name={entry.kind === 'folder' ? 'folder' : 'model-file'} size={19} />
                <span title={entry.name}>{entry.name}</span>
                {entry.kind === 'folder' ? (
                  <Icon name="chevron" size={15} />
                ) : (
                  <small>{fileSize(entry.bytes ?? 0)}</small>
                )}
              </button>
            ))
          ) : (
            <div className="local-model-browser__empty">
              <Icon name="folder" size={26} />
              <strong>{tr('No model files here')}</strong>
              <p className="small muted">
                {tr('Open another folder or enter a model’s full path above.')}
              </p>
            </div>
          )}
        </div>
        {error ? <ErrorNotice message={error} /> : null}
      </div>
    </Dialog>
  );
}
