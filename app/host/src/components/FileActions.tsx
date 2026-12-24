import { useState } from 'react';
import { fileAction, type Deliverable } from '../lib/deliverables';
import { tr } from '../lib/i18n';
import { pushToast } from '../lib/store';
import { plainFailureText } from '../lib/plain-errors';
import { Icon } from './ui';

const problem = (title: string, e: unknown) => pushToast('error', tr(title), plainFailureText(e instanceof Error ? e.message : String(e)).message);

export function FileActions({ file, sessionId, compact = false, label }: { file: Deliverable; sessionId: string; compact?: boolean; label?: string }) {
  const [saving, setSaving] = useState(false);
  async function download() {
    setSaving(true);
    try {
      const { path } = await fileAction.download(sessionId, file.abs || file.path);
      pushToast('success', tr('Saved to {0}', [path]));
    } catch (err) {
      problem('Download failed', err);
    } finally {
      setSaving(false);
    }
  }
  const reveal = () => fileAction.open(sessionId, file.abs || file.path, 'folder').catch(err => problem('The folder was not opened', err));
  return <span className="file-actions">
    <button type="button" className="fcard__preview" title={tr('Download {0}', [file.name])} aria-label={tr('Download {0}', [file.name])} disabled={saving} onClick={download}>
      <Icon name="download" size={15}/>{compact ? null : <span>{label || tr('Download')}</span>}
    </button>
    <button type="button" className="fcard__preview" title={tr('Show in folder')} aria-label={tr('Show in folder') + ' · ' + file.name} onClick={reveal}>
      <Icon name="folder" size={15}/>
    </button>
  </span>;
}
