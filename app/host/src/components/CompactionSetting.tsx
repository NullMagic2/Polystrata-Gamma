import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { Btn, Select } from './ui';

type Counts = { thresholdTokens: number; retainTokens: number };
interface RamRagView {
  enabled: boolean;
  activeTokens: number;
  savedEnabled: boolean | null;
  savedActiveTokens: number | null;
  defaultActiveTokens: number;
  minActiveTokens: number;
  maxActiveTokens: number;
}
interface CompactionView {
  tokenMinimum: Counts;
  choice: {
    thresholdTokens: number | null;
    retainTokens: number | null;
    thresholdRatio: number | null;
    headroomFraction: number | null;
    ramRagEnabled?: boolean | null;
    ramRagActiveTokens?: number | null;
  };
  effective: { thresholdRatio: number; headroomFraction: number };
  ramRag?: RamRagView;
  model: Counts & { name: string; context: number; percent: number } | null;
}

/** The choices offered as whole percents; the default of 80 is named so the person can find their way back. */
const AT = [60, 70, 75, 80, 85, 90, 95] as const;
/** How much of the room the conversation has is kept free before summarising: less room means it starts later. */
const RESERVE = [{ value: '0.25', label: 'Much more' }, { value: '0.125', label: 'PolyStrata’s usual' }, { value: '0.06', label: 'Less' }, { value: '0.02', label: 'Almost none' }] as const;
/** Active working-context caps for local RAM-RAG archiving (tokens). */
const RAM_RAG_CAPS = [12288, 16384, 24000, 32768, 49152, 65536, 98304, 131072] as const;
const grouped = (n: number) => n.toLocaleString(localeTag());
const formatCap = (n: number) => (n === 0 ? tr('Off') : n % 1024 === 0 ? `${n / 1024}K` : n % 1000 === 0 ? `${n / 1000}K` : grouped(n));

export function CompactionSetting() {
  const [view, setView] = useState<CompactionView | null>(null);
  const [problem, setProblem] = useState('');
  const [pending, setPending] = useState(false);
  const [start, setStart] = useState('');
  const [keep, setKeep] = useState('');
  const [customCap, setCustomCap] = useState('');
  const displayed = (v: CompactionView, key: keyof Counts) => {
    const n = v.choice[key];
    return n == null ? '' : String(v.model && n > v.model.context ? v.model[key] : n);
  };
  const displayedCap = (v: CompactionView) => {
    const n = v.ramRag?.savedActiveTokens;
    return n != null && n > 0 ? String(n) : '';
  };
  function show(v: CompactionView) {
    setView(v);
    setStart(displayed(v, 'thresholdTokens'));
    setKeep(displayed(v, 'retainTokens'));
    setCustomCap(displayedCap(v));
  }
  useEffect(() => {
    let alive = true;
    api.get<CompactionView>('/api/agent/compaction').then(v => { if (alive) show(v); })
      .catch(error => { if (alive) setProblem(String(error)); });
    return () => { alive = false; };
  }, []);
  if (!view) return <span className="xs muted">{problem || tr("Loading…")}</span>;
  const save = async (patch: Record<string, number | boolean | null>) => {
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
  const rr = view.ramRag;
  const rrEnabled = rr ? rr.enabled : true;
  const rrCapValue = rr ? (rr.savedActiveTokens === null ? 'auto' : String(rr.savedActiveTokens)) : 'auto';
  const rrCapOffered = [
    ...RAM_RAG_CAPS.map(n => ({ value: String(n), label: tr("{0} tokens", [formatCap(n)]) })),
    { value: '0', label: tr("Off (use full window)") },
  ];
  const rrCapOptions = options(rrCapOffered, rr && rr.savedActiveTokens !== null ? rr.savedActiveTokens : null, n => tr("{0} tokens", [grouped(n)]));
  const rrModeValue = rr ? (rr.savedEnabled === null ? 'auto' : rr.savedEnabled ? 'on' : 'off') : 'auto';
  const customCapDirty = rr ? customCap !== displayedCap(view) : false;
  const customCapNum = Number(customCap);
  const customCapInvalid = !!rr && !!customCap && (!Number.isInteger(customCapNum) || customCapNum < rr.minActiveTokens || customCapNum > rr.maxActiveTokens);
  return <form className="stack compaction-settings" onSubmit={e => {
    e.preventDefault();
    if (!pending && dirty && !invalid) void save({
      ...(start !== displayed(view, 'thresholdTokens') ? { thresholdTokens: start ? Number(start) : null } : {}),
      ...(keep !== displayed(view, 'retainTokens') ? { retainTokens: keep ? Number(keep) : null } : {}),
    });
  }}>
    {rr ? <div className="stack" style={{ gap: 6 }}>
      <span className="small">{tr("Active context cap (RAM-RAG)")}</span>
      <Select
        translateLabels={false}
        disabled={pending || !rrEnabled}
        ariaLabel={tr("Active context cap (RAM-RAG)")}
        value={rrCapValue}
        options={[
          { value: 'auto', label: `${tr("Automatic")} (${formatCap(rr.savedActiveTokens === null ? rr.activeTokens : rr.defaultActiveTokens)})` },
          ...rrCapOptions,
        ]}
        onChange={value => void save({ ramRagActiveTokens: value === 'auto' ? null : Number(value) })}
      />
      <span className="xs muted">
        {rrEnabled
          ? (rr.activeTokens > 0
              ? tr("Keeps active local prompts under {0} tokens and archives older text to instant in-RAM search.", [grouped(rr.activeTokens)])
              : tr("Active cap is off. Older turns archive only when the full context threshold is reached."))
          : tr("RAM-RAG archiving is off. Older turns use standard LLM summarization.")}
      </span>
    </div> : null}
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
        {rr ? <>
          <span>{tr("In-RAM context archiving (RAM-RAG)")}</span>
          <Select
            translateLabels={false}
            disabled={pending}
            ariaLabel={tr("In-RAM context archiving (RAM-RAG)")}
            value={rrModeValue}
            options={[
              { value: 'auto', label: `${tr("Automatic")} (${tr("On")})` },
              { value: 'on', label: tr("On") },
              { value: 'off', label: tr("Off") },
            ]}
            onChange={value => void save({ ramRagEnabled: value === 'auto' ? null : value === 'on' })}
          />
          <label className="input-field">
            <span>{tr("Custom active cap (tokens)")}</span>
            <span className="row">
              <input
                className="st-input"
                type="number"
                min={rr.minActiveTokens}
                max={rr.maxActiveTokens}
                step={1024}
                disabled={pending || !rrEnabled}
                placeholder={grouped(rr.defaultActiveTokens)}
                value={customCap}
                onChange={e => setCustomCap(e.target.value)}
              />
              <Btn
                size="sm"
                type="button"
                disabled={pending || !rrEnabled || !customCapDirty || customCapInvalid}
                onClick={() => void save({ ramRagActiveTokens: customCap ? Number(customCap) : null })}
              >
                {tr("Save")}
              </Btn>
            </span>
          </label>
          {customCapInvalid ? <span role="alert">{tr("Enter a number between {0} and {1}.", [grouped(rr.minActiveTokens), grouped(rr.maxActiveTokens)])}</span> : null}
        </> : null}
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
