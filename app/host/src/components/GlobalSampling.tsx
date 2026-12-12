import { useEffect, useId, useState } from 'react';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { StudioSection } from './Studio';
import { Btn } from './ui';

const fields = [
    ['temperature', 'Temperature', 0, false],
    ['dry_multiplier', 'DRY multiplier (0 disables)', 0, false],
    ['dry_base', 'DRY base', 1, false],
    ['dry_allowed_length', 'DRY allowed length (tokens)', 0, true],
    ['dry_penalty_last_n', 'DRY history (−1 uses the full context)', -1, true],
] as const;
type Key = typeof fields[number][0];
type Values = Record<Key, number>;

// Settings can open over the model picker. Reflect saves in both mounted forms.
const listeners = new Set<(values: Values) => void>();

export function GlobalSampling({ inline = false }: { inline?: boolean }) {
    const id = useId();
    const [draft, setDraft] = useState<Partial<Record<Key, string>>>({});
    const [saved, setSaved] = useState<Values>();
    const [pending, setPending] = useState(false);
    const [message, setMessage] = useState('');
    const [error, setError] = useState('');
    useEffect(() => {
        let loading = true;
        const sync = (values: Values) => {
            loading = false;
            setSaved(values);
            setDraft(Object.fromEntries(fields.map(([key]) => [key, String(values[key])])));
            setError('');
            setMessage('');
        };
        listeners.add(sync);
        api.get<Values>('/api/native/global-sampling').then(values => {
            if (loading) sync(values);
        }).catch(e => { if (loading) setError(e.message); });
        return () => {
            loading = false;
            listeners.delete(sync);
        };
    }, []);
    function edit(key: Key, value: string) {
        setDraft(current => ({ ...current, [key]: value }));
        setMessage('');
        setError('');
    }
    function adjust(key: Key, min: number, direction: number) {
        const current = Number(draft[key] || saved?.[key]);
        // Native step=0.1 snaps 1.75 to 1.8. Step relative to the value instead.
        const next = Number((current + direction / 10).toPrecision(15));
        edit(key, String(Math.max(min, next)));
    }
    const dirty = saved && fields.some(([key]) => draft[key] !== '' && Number(draft[key]) !== saved[key]);
    const form = <section className={inline ? "native-sampling stack stack--sm" : "st-card stack stack--sm"}>
        <h3 className={inline ? "native-choice__label" : undefined}>{tr('Generation settings')}</h3>
        <p className="small muted">{tr('These settings apply to new requests across local models. DRY reduces the probability of continuing a repeated token sequence.')}</p>
        {saved && <form className={inline ? "native-sampling__fields" : "stack stack--sm"} onSubmit={async e => {
            e.preventDefault();
            setPending(true);
            setError('');
            try {
                const values = Object.fromEntries(fields.map(([key]) => [key, Number(draft[key])]));
                const updated = await api.post<Values>('/api/native/global-sampling', values);
                for (const sync of listeners) sync(updated);
                setMessage('Saved');
            } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
            finally { setPending(false); }
        }}>
            {fields.map(([key, label, min, tokenCount]) => {
                const value = Number(draft[key]);
                const inputId = id + key;
                const effective = Math.round(value);
                const showEffective = tokenCount && Number.isFinite(value) && !Number.isInteger(value);
                return <div key={key} className={inline ? "native-choice__col small" : "native-setting-row"}>
                    <label htmlFor={inputId}><strong>{tr(label)}</strong></label>
                    <div className="sampling-stepper">
                        <input id={inputId} className="st-input" type="number" required min={min} step="any"
                            max={tokenCount ? 2147483647 : undefined} disabled={pending} value={draft[key] ?? ''}
                            onChange={e => edit(key, e.target.value)}
                            onKeyDown={e => {
                                if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
                                e.preventDefault();
                                adjust(key, min, e.key === 'ArrowUp' ? 1 : -1);
                            }}/>
                        <button type="button" disabled={pending || value <= min} aria-label={tr('Decrease {0} by 0.1', [tr(label)])}
                            onClick={() => adjust(key, min, -1)}>−</button>
                        <button type="button" disabled={pending || (tokenCount && value >= 2147483647)}
                            aria-label={tr('Increase {0} by 0.1', [tr(label)])} onClick={() => adjust(key, min, 1)}>+</button>
                    </div>
                    {showEffective && <small className="muted sampling-effective" aria-live="polite">
                        {effective === -1 ? tr('Uses the full context') : tr('Effective token count is {0}', [effective])}
                    </small>}
                </div>;
            })}
            <div className="row"><Btn type="submit" disabled={!dirty || pending}>{tr('Save')}</Btn>
            {message && <span className="small muted" role="status">{tr(message)}</span>}</div>
        </form>}
        {error && <p role="alert">{error}</p>}
    </section>;
    if (!inline) return form;
    return <StudioSection icon="sliders" label={tr('Generation settings')}
        value={saved ? tr('Temp {0} · DRY {1}', [saved.temperature.toLocaleString(localeTag()), saved.dry_multiplier.toLocaleString(localeTag())]) : undefined}>
        {form}
    </StudioSection>;
}
