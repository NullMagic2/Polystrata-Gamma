import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Select } from './ui';

const endpoint = '/api/native/inference-power';
type Profile = { mode: 'quiet' | 'balanced' | 'maximum' };

export function InferencePowerSetting() {
  const [profile, setProfile] = useState<Profile | null>(null);
  const [saving, setSaving] = useState(false);
  const [problem, setProblem] = useState('');

  useEffect(() => {
    let alive = true;
    api.get<Profile>(endpoint).then(v => { if (alive) setProfile(v); })
      .catch(error => { if (alive) setProblem(String(error)); });
    return () => { alive = false; };
  }, []);

  async function save(mode: string) {
    setSaving(true);
    setProblem('');
    try { setProfile(await api.post<Profile>(endpoint, { mode })); }
    catch { setProblem(tr('The choice was not saved.')); }
    finally { setSaving(false); }
  }

  return <span className="stack">
    {profile ? <Select ariaLabel={tr('Inference power')} value={profile.mode} disabled={saving}
      options={[
        { value: 'quiet', label: 'Quiet' },
        { value: 'balanced', label: 'Balanced' },
        { value: 'maximum', label: 'Maximum performance' },
      ]} onChange={mode => void save(mode)} /> : !problem && <span className="xs muted">{tr('Loading…')}</span>}
    {problem && <span className="xs" role="alert">{problem}</span>}
  </span>;
}
