import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { Btn, Select } from './ui';

type Counts = { thresholdTokens: number; retainTokens: number };
interface CompactionView {
  tokenMinimum: Counts;
  choice: { thresholdTokens: number | null; retainTokens: number | null; thresholdRatio: number | null; headroomFraction: number | null };
  effective: { thresholdRatio: number; headroomFraction: number };
  model: Counts & { name: string; context: number; percent: number } | null;
}

/** The choices offered as whole percents; the default of 80 is named so the person can find their way back. */
const AT = [60, 70, 75, 80, 85, 90, 95] as const;
/** How much of the room the conversation has is kept free before summarising: less room means it starts later. */
const RESERVE = [{ value: '0.25', label: 'Much more' }, { value: '0.125', label: 'PolyStrata’s usual' }, { value: '0.06', label: 'Less' }, { value: '0.02', label: 'Almost none' }] as const;
const grouped = (n: number) => n.toLocaleString(localeTag());

export function CompactionSetting() {
  const [view, setView] = useState<CompactionView | null>(null);
  const [problem, setProblem] = useState('');
  const [pending, setPending] = useState(false);
  const [start, setStart] = useState('');
  const [keep, setKeep] = useState('');
  const displayed = (v: CompactionView, key: keyof Counts) => {
    const n = v.choice[key];
    return n == null ? '' : String(v.model && n > v.model.context ? v.model[key] : n);
  };
  function show(v: CompactionView) {
    setView(v);
    setStart(displayed(v, 'thresholdTokens'));
    setKeep(displayed(v, 'retainTokens'));
  }
  useEffect(() => {
    let alive = true;
    api.get<CompactionView>('/api/agent/compaction').then(v => { if (alive) show(v); })
      .catch(error => { if (alive) setProblem(String(error)); });
    return () => { alive = false; };
  }, []);
  if (!view) return <span className="xs muted">{problem || tr("Loading…")}</span>;
  const save = async (patch: Record<string, number | null>) => {
    setPending(true);
    setProblem('');
    try { show(await api.post<CompactionView>('/api/agent/compaction', patch)); }
    catch { setProblem(tr("The choice was not saved.")); }
    finally { setPending(false); }
  };
  const dirty = start !== displayed(view, 'thresholdTokens') || keep !== displayed(view, 'retainTokens');
  const invalid = !!start && !!keep && Number(keep) >= Number(start);
  const atValue = view.choice.thresholdRatio === null ? 'auto' : String(Math.round(view.choice.thresholdRatio * 100));
  const reserveValue = view.choice.headroomFraction === null ? 'auto' : String(view.choice.headroomFraction);
  /** A saved number that is not one of the offered ones (an environment value, an older choice) still has to show. */
  const options = (offered: { value: string; label: string }[], current: number | null, label: (n: number) => string) =>
    current !== null && !offered.some(o => o.value === String(current)) ? [...offered, { value: String(current), label: label(current) }] : offered;
  const atOptions = options(AT.map(p => ({ value: String(p), label: `${p}%` })), atValue === 'auto' ? null : Number(atValue), n => `${n}%`);
  const reserveOptions = options(RESERVE.map(r => ({ value: r.value, label: tr(r.label) })), view.choice.headroomFraction, n => `${Math.round(n * 100)}%`);
  return <form className="stack compaction-settings" onSubmit={e => {
    e.preventDefault();
    if (!pending && dirty && !invalid) void save({
      ...(start !== displayed(view, 'thresholdTokens') ? { thresholdTokens: start ? Number(start) : null } : {}),
      ...(keep !== displayed(view, 'retainTokens') ? { retainTokens: keep ? Number(keep) : null } : {}),
    });
  }}>
    <label className="input-field">
      <span className="small">{tr("Summarize after (tokens)")}</span>
      <input className="st-input" type="number" min={view.tokenMinimum.thresholdTokens} max={view.model?.context} step={1}
        disabled={pending} placeholder={tr("Automatic")} value={start} onChange={e => setStart(e.target.value)} />
    </label>
    <label className="input-field">
      <span className="small">{tr("Keep recent history (tokens)")}</span>
      <input className="st-input" type="number" min={view.tokenMinimum.retainTokens} max={view.model?.context} step={1}
        disabled={pending} placeholder={tr("Automatic")} value={keep} onChange={e => setKeep(e.target.value)} />
    </label>
    {invalid && <span className="xs" role="alert">{tr("Keep fewer tokens than the summarization threshold.")}</span>}
    <span className="row" style={{ justifyContent: 'space-between' }}>
      <Btn size="sm" variant="ghost" disabled={pending || (!start && !keep && !dirty)} onClick={() => { setStart(''); setKeep(''); }}>{tr("Automatic")}</Btn>
      <Btn size="sm" type="submit" disabled={pending || !dirty || invalid}>{tr("Save")}</Btn>
    </span>
    <span className="xs muted" aria-live="polite">
      {view.model
        ? tr("{0} · {1} tokens. Summarize at {2} and keep about {3}.", [view.model.name, grouped(view.model.context), grouped(view.model.thresholdTokens), grouped(view.model.retainTokens)])
        : tr("Load a model to see the number for your window.")}
    </span>
    <details className="xs">
      <summary>{tr("Advanced")}</summary>
      <div className="stack" style={{ marginTop: 8 }}>
        {!start && <>
          <span>{tr("Start summarizing older messages")}</span>
          <Select translateLabels={false} disabled={pending || dirty} ariaLabel={tr("Start summarizing older messages")} value={atValue}
            options={[{ value: 'auto', label: `${tr("Automatic")} (${Math.round(view.effective.thresholdRatio * 100)}%)` }, ...atOptions]}
            onChange={value => void save({ thresholdRatio: value === 'auto' ? null : Number(value) / 100 })}/>
        </>}
        <span>{tr("Room kept free before summarizing")}</span>
        <Select translateLabels={false} disabled={pending || dirty} ariaLabel={tr("Room kept free before summarizing")} value={reserveValue}
          options={[{ value: 'auto', label: `${tr("Automatic")} (${Math.round(view.effective.headroomFraction * 100)}%)` }, ...reserveOptions]}
          onChange={value => void save({ headroomFraction: value === 'auto' ? null : Number(value) })}/>
        <span className="muted">{tr("PolyStrata keeps some of the window free so a summary and an answer still fit. Less room starts summarizing later.")}</span>
      </div>
    </details>
    {problem && <span className="xs" role="alert">{problem}</span>}
  </form>;
}
