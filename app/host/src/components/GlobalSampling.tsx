import { useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { Icon, Select } from './ui';

const fields = {
    temperature: 'Temperature',
    dry_multiplier: 'Reduce repetition (DRY)',
    dry_base: 'DRY base',
    dry_allowed_length: 'Allowed repetition (tokens)',
    dry_penalty_last_n: 'DRY history (−1 uses the full context)',
} as const;
type Key = keyof typeof fields;
type Values = Record<Key, number> & { model_temperature: boolean };
const keys = Object.keys(fields) as Key[];
const historyPresets = [-1, 0, 512, 2048, 8192];
const endpoint = '/api/native/global-sampling';
const AUTO_SAVE_DEBOUNCE_MS = 300;
const tokenCount = (key: Key) => key === 'dry_allowed_length' || key === 'dry_penalty_last_n';
const minimum = (key: Key) => key === 'dry_base' ? 1 : key === 'dry_penalty_last_n' ? -1 : 0;
const maximum = (key: Key) => tokenCount(key) ? 2147483647 : 3.4028234e38;
const parse = (text: string) => /^-?(?:\d+[.,]?\d*|[.,]\d+)(?:e[+-]?\d+)?$/i.test(text.trim())
    ? Number(text.replace(',', '.')) : NaN;
const localized = (n: number) => String(n).replace('.', (1.1).toLocaleString(localeTag()).charAt(1));

// Settings can open over the model picker. Reflect saves in all mounted forms.
const listeners = new Set<(values: Values, source?: object) => void>();

export function GlobalSampling({ inline = false }: { inline?: boolean }) {
    const id = useId();
    const instanceToken = useRef({});
    const saveSeqRef = useRef(0);
    const [open, setOpen] = useState(!inline);
    const [draft, setDraft] = useState<Partial<Record<Key, string>>>({});
    const [saved, setSaved] = useState<Values>();
    const [modelTemp, setModelTemp] = useState(true);
    const [customHistory, setCustomHistory] = useState(false);
    const [restoring, setRestoring] = useState(false);
    const [message, setMessage] = useState('');
    const [error, setError] = useState('');

    function populate(values: Values) {
        setDraft(Object.fromEntries(keys.map(key => [key, localized(values[key])])));
        setModelTemp(values.model_temperature);
        setCustomHistory(!historyPresets.includes(values.dry_penalty_last_n));
        setError('');
        setMessage('');
    }
    useEffect(() => {
        let loading = true;
        const sync = (values: Values, source?: object) => {
            loading = false;
            setSaved(values);
            if (source !== instanceToken.current) populate(values);
        };
        listeners.add(sync);
        api.get<Values>(endpoint).then(values => {
            if (loading) sync(values);
        }).catch(e => { if (loading) setError(e.message); });
        return () => {
            loading = false;
            listeners.delete(sync);
        };
    }, []);

    async function persist(payload: Values) {
        const seq = ++saveSeqRef.current;
        setError('');
        try {
            const updated = await api.post<Values>(endpoint, payload);
            if (seq !== saveSeqRef.current) return;
            for (const sync of listeners) sync(updated, instanceToken.current);
            setMessage('Saved');
        } catch (err) {
            if (seq === saveSeqRef.current) setError(err instanceof Error ? err.message : String(err));
        }
    }

    async function restore() {
        setRestoring(true);
        try {
            const defaults = await api.get<Values>(endpoint + '?defaults=1');
            populate(defaults);
            await persist(defaults);
        }
        catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { setRestoring(false); }
    }
    function edit(key: Key, value: string) {
        setDraft(current => ({ ...current, [key]: value }));
        setMessage('');
        setError('');
    }
    const value = (key: Key) => parse(draft[key] ?? '');
    const valid = (key: Key) => value(key) >= minimum(key) && value(key) <= maximum(key);
    const dirty = !!saved && keys.every(valid) && (modelTemp !== saved.model_temperature || keys.some(key => value(key) !== saved[key]));
    const payloadSig = dirty ? JSON.stringify([modelTemp, ...keys.map(value)]) : '';

    useEffect(() => {
        if (!dirty || !payloadSig || restoring) return;
        const payload = { ...Object.fromEntries(keys.map(key => [key, value(key)])), model_temperature: modelTemp } as Values;
        const timer = setTimeout(() => { void persist(payload); }, AUTO_SAVE_DEBOUNCE_MS);
        return () => clearTimeout(timer);
    }, [payloadSig, restoring]);

    function numeric(key: Key) {
        const n = value(key);
        return <input id={id + key} className="generation-number" dir="ltr" inputMode="decimal"
            aria-label={tr(fields[key])} aria-invalid={!valid(key)} required disabled={restoring}
            value={draft[key] ?? ''} onChange={e => edit(key, e.target.value)}
            onBlur={() => { if (valid(key)) edit(key, localized(n)); }}
            onKeyDown={e => {
                if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
                e.preventDefault();
                // Step relative to the precise value, so 1.75 becomes 1.85.
                const current = valid(key) ? n : saved?.[key] ?? minimum(key);
                const next = Number((current + (e.key === 'ArrowUp' ? .1 : -.1)).toPrecision(15));
                edit(key, localized(Math.min(maximum(key), Math.max(minimum(key), next))));
            }}/>;
    }
    function effective(key: Key) {
        const n = value(key);
        if (!valid(key) || Number.isInteger(n)) return null;
        return <small aria-live="polite">{Math.round(n) === -1 ? tr('Uses the full context')
            : tr('Effective token count is {0}', [Math.round(n)])}</small>;
    }
    function slider(key: 'temperature' | 'dry_multiplier') {
        const temp = key === 'temperature';
        const n = valid(key) ? value(key) : 0;
        // The slider covers the usual range. Keep larger typed or stored values intact.
        const max = Math.max(2, Math.ceil(saved?.[key] ?? 0), Math.ceil(n));
        return <div className={temp ? 'generation-slider' : 'generation-slider generation-dry'}>
            <div className="generation-top">
                <span><Icon name={temp ? 'thermometer' : 'repeat'} size={18}/></span>
                <label htmlFor={id + key + '-range'}>{tr(fields[key])}</label>
                {temp && modelTemp ? null : numeric(key)}
            </div>
            {temp && <label className="generation-model-default">
                <input type="checkbox" id={modelTemp ? id + key + '-range' : undefined} checked={modelTemp} disabled={restoring}
                    onChange={event => {
                        if (!valid('temperature')) edit('temperature', localized(saved?.temperature ?? 0.6));
                        setModelTemp(event.target.checked);
                        setMessage('');
                    }}/>
                {tr('Model default')}
            </label>}
            {!(temp && modelTemp) && <><input id={id + key + '-range'} type="range" min={0} max={max} step={0.1} value={n}
                style={{ '--fill': Math.min(100, n * 100 / max) + '%' } as CSSProperties}
                disabled={restoring} onChange={e => edit(key, localized(e.target.valueAsNumber))}/>
            <div className="generation-scale">
                <span>{temp ? tr('More precise') : tr('Off')}</span>
                <span>{temp ? tr('More creative') : tr('Stronger')}</span>
            </div></>}
        </div>;
    }
    const title = <><Icon name="sliders" size={17}/>{tr('Generation settings')}</>;
    return <section className={'generation-panel' + (inline ? ' generation-inline' : '') + (open ? ' generation-open' : '')}>
        <header className="generation-head">
            {inline ? <button className="generation-toggle" type="button" aria-expanded={open} aria-controls={id + 'body'} onClick={() => setOpen(!open)}>
                {title}
                {!open && saved && <span>{tr('Temp {0} · DRY {1}', [saved.model_temperature ? tr('Model default') : saved.temperature.toLocaleString(localeTag()), saved.dry_multiplier.toLocaleString(localeTag())])}</span>}
                <Icon name="chevron" size={14}/>
            </button> : <h3>{title}</h3>}
            {open && saved && <button type="button" className="generation-reset" disabled={restoring} onClick={restore}>
                <Icon name="refresh" size={16}/>{tr('Restore defaults')}
            </button>}
        </header>
        <div id={id + 'body'} hidden={!open}>
            {saved && <form onSubmit={e => e.preventDefault()}>
                <div className="generation-sliders">{slider('temperature')}{slider('dry_multiplier')}</div>
                <details className="generation-advanced" open>
                    <summary><Icon name="sliders" size={16}/>{tr('DRY settings')}<Icon name="chevron" size={14}/></summary>
                    <div className="generation-grid">
                        <div><label htmlFor={id + 'dry_base'}>{tr(fields.dry_base)}</label>{numeric('dry_base')}</div>
                        <div><label htmlFor={id + 'dry_allowed_length'}>{tr(fields.dry_allowed_length)}</label>
                            {numeric('dry_allowed_length')}{effective('dry_allowed_length')}</div>
                        <div><span>{tr('History')}</span>
                            <Select ariaLabel={tr('History')} disabled={restoring}
                                value={customHistory ? 'custom' : draft.dry_penalty_last_n ?? '-1'}
                                options={[...historyPresets.map(n => ({ value: String(n), label: n === -1 ? tr('Full context')
                                    : n === 0 ? tr('Off') : tr('{0} tokens', [n.toLocaleString(localeTag())]) })),
                                    { value: 'custom', label: tr('Custom') }]}
                                onChange={v => {
                                    setCustomHistory(v === 'custom');
                                    if (v !== 'custom') edit('dry_penalty_last_n', v);
                                }}/>
                            {customHistory && <>{numeric('dry_penalty_last_n')}{effective('dry_penalty_last_n')}</>}
                        </div>
                    </div>
                </details>
                <footer className="generation-actions">
                    <span><Icon name="layers" size={16}/>{tr('All local models')}</span>
                    {message && <span role="status">{tr(message)}</span>}
                </footer>
            </form>}
            {error && <p role="alert">{error}</p>}
        </div>
    </section>;
}
