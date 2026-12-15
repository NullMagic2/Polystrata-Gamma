import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { activeStatusWords, formatTurnElapsed, isPlayful, promptProgress, useLiveStatus } from '../lib/live-status';
import { useNative } from '../lib/native';

/**
 * The line under the newest message while the model works: a live pulse, what stage/action it is doing now,
 * active generation speed, elapsed duration, and token count — plus an amber stall cue if engine & stream sit idle >45s.
 */
export function StatusLine({
  sessionId,
  startedAt,
  tokens,
  tps,
  stageTitle,
  completedStages,
  hasContent,
  hasReasoning,
}: {
  sessionId: string | null;
  startedAt: number;
  tokens?: number;
  tps?: number;
  stageTitle?: string | null;
  completedStages?: number;
  hasContent?: boolean;
  hasReasoning?: boolean;
}) {
  const frame = useLiveStatus(sessionId);
  const instanceId = frame?.args?.instanceId;
  const engine = useNative(n => {
    if (instanceId === null) return undefined;
    const selected = n?.instances.find(i => i.id === (instanceId ?? n.defaultId) && i.status === 'ready');
    return selected ?? (instanceId === undefined ? n?.instances.find(i => i.status === 'ready') : undefined);
  });
  const live = engine?.metrics?.live;
  const enginePhase = live?.state ?? engine?.phase;
  const engineSpeed = Number(enginePhase === 'reading'
    ? live?.prefill_tok_s_mean ?? live?.prompt_per_second
    : live?.tok_s ?? live?.tps ?? live?.predicted_per_second);

  const [now, setNow] = useState(() => Date.now());
  const [rotation, setRotation] = useState(0);
  const lastActivityRef = useRef<number>(Date.now());
  const count = frame?.tokens ?? tokens;

  useEffect(() => {
    lastActivityRef.current = Date.now();
  }, [frame?.seq, frame?.receivedAt, count, tps, enginePhase, live?.prompt_read, live?.generated]);

  useEffect(() => {
    if (!frame) return;
    const tick = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(tick);
  }, [!!frame]);

  const playful = !!frame && isPlayful(frame);
  useEffect(() => {
    if (!playful) return;
    const spin = setInterval(() => setRotation(r => r + 1), 3500);
    return () => clearInterval(spin);
  }, [playful]);

  if (!frame) return null;

  const silentSec = Math.floor(Math.max(0, now - lastActivityRef.current) / 1000);
  const stalled = frame.phase === 'waiting' && (!enginePhase || enginePhase === 'idle') && silentSec >= 45;
  const reading = frame.phase === 'waiting' && enginePhase === 'reading';
  const progress = frame.phase === 'waiting' ? promptProgress(live, (now - startedAt) / 1000) : null;
  const speed = !reading && tps && tps > 0 ? tps : engineSpeed;
  const shownTps = !stalled && !progress?.queued && Number.isFinite(speed) && speed > 0 ? speed : null;
  const effectivePhase = (frame.phase === 'answering' && hasContent === false && hasReasoning) ? 'thinking' : frame.phase;
  const label = activeStatusWords(frame, rotation, {
    stageTitle,
    completedStages,
    enginePhase: progress?.queued ? null : enginePhase || null,
    tps: shownTps,
    stalledSec: stalled ? silentSec : 0,
    hasContent,
    hasReasoning,
  });

  return (
    <div className="live-status" data-phase={effectivePhase} data-stalled={stalled ? 'true' : undefined} aria-live="off">
      <span className="live-status__pulse" aria-hidden="true"><i/><i/></span>
      <span className="live-status__verb" key={playful ? rotation : frame.code + String(frame.args?.target ?? '') + (stalled ? ':stalled' : '')} title={label}>{label}</span>
      {progress && !progress.queued && <>
        <progress className="live-status__read" value={progress.done} max={progress.total} aria-label={label}/>
        <span className="live-status__tokens">{progress.pct}% · {progress.done.toLocaleString()} / {tr('{0} tokens', [progress.total.toLocaleString()])}</span>
      </>}
      {shownTps && (reading || frame.phase === 'thinking' || frame.phase === 'preparing' || frame.phase === 'answering' || enginePhase === 'prompt' || enginePhase === 'generating')
        ? <span className="live-status__speed">{shownTps.toFixed(1)} tok/s</span>
        : null}
      <span className="live-status__time">{formatTurnElapsed(startedAt, now)}</span>
      <span className="live-status__tokens">{!reading && count ? tr('{0} tokens', [count.toLocaleString()]) : ''}</span>
    </div>
  );
}
