import { useState } from 'react';
import { refreshNative, type OffloadBudget } from '../lib/native';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { Select } from './ui';

const size = (mib: number) => (mib / 1024).toLocaleString(localeTag(), {maximumFractionDigits: 2}) + ' GiB';

export function OffloadBudgetPicker({budget, disabled}: {budget: OffloadBudget; disabled: boolean}) {
    const [pending, setPending] = useState<number | null>();
    const [error, setError] = useState('');
    const {mib, defaultMiB, maxMiB} = budget;
    const values = new Set<number>();
    for (let n = 1024; n < maxMiB; n += 1024) values.add(n);
    if (mib !== null) values.add(mib);
    values.add(maxMiB);
    const options = [
        {value: 'auto', label: tr('Automatic') + ' · 40% · ' + size(defaultMiB)},
        ...[...values].sort((a,b) => a-b).map(n => ({value: String(n), label: size(n) + (n === maxMiB ? ' · 90%' : '')})),
    ];
    const label = tr('RAM for offloading');
    return <div className="native-choice__col">
        <span className="native-choice__label">{label}</span>
        <Select ariaLabel={label} options={options} value={String((pending === undefined ? mib : pending) ?? 'auto')}
            disabled={disabled || pending !== undefined} onChange={async choice => {
                const value = choice === 'auto' ? null : Number(choice);
                setPending(value);
                setError('');
                try { await api.post('/api/native/offload-budget', {mib:value}); await refreshNative(); }
                catch (e) { setError(e instanceof Error ? e.message : String(e)); }
                finally { setPending(undefined); }
            }}/>
        <small>{tr('Shared by context and Engram across local models.')}</small>
        {error && <small role="alert">{error}</small>}
    </div>;
}
