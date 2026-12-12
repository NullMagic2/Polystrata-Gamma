import { Icon } from './ui';
import { localeTag, tr } from '../lib/i18n';
import { useEffect } from 'react';
import {reserveFit} from '../lib/native-fit';
import { api } from '../lib/client';
import { useNative } from '../lib/native';
import { useStore } from '../lib/store';
import { PcFitCard, type PcLive } from './PcFitCard';

const tenth = (n: number | null | undefined) => typeof n === 'number' && Number.isFinite(n) ? Math.round(n * 10) / 10 : null;
const bytesGb = (n: unknown) => typeof n === 'number' && Number.isFinite(n) && n >= 0 ? Math.round((n / 1024 ** 3) * 10) / 10 : null;

/**
 * "This computer" with the host's own readings: while the Models page is open the host reads the card every few seconds (the same ask the
 * Monitor makes), and the free graphics memory and RAM come from those readings, not from a guess. It subscribes to the three numbers only,
 * so the Models page itself does not redraw on every reading.
 */
export function PcComputer(props: Omit<React.ComponentProps<typeof PcFitCard>, 'live'> & { vramAllGb?: number; memoryReserve?:{ramGiB:number;gpuMiB:number} }) {
  useMonitorRefresh();
  const live = useReadings(props);
  const fit = props.memoryReserve ? reserveFit(props.fit,{ramGb:live.freeRamGb??props.ramGb,gpuGb:live.freeVramGb??props.vramGb},props.memoryReserve) : props.fit;
  return <PcFitCard {...props} fit={fit} live={live}/>;
}

export function useMonitorRefresh() {
  useEffect(() => {
    const ask = () => { if (typeof document === 'undefined' || document.visibilityState !== 'hidden') void api.get('/api/monitor').catch(() => undefined); };
    ask();
    const timer = setInterval(ask, 10000);
    return () => clearInterval(timer);
  }, []);
}

type Memory = { vramAllGb?: number; vramGb: number; ramGb: number | null };
export function useReadings(props: Memory) {
  const native = useNative();
  const nativeHw = native?.instances.find(i => i.metrics?.hardware)?.metrics?.hardware;
  const hostVramUsed = useStore(s => tenth(s.monitor?.hardware?.vramUsedGb));
  const hostRamUsed = useStore(s => tenth(s.monitor?.hardware?.ramUsedGb));
  const vramUsed = bytesGb(nativeHw?.gpu_mem_used) ?? hostVramUsed;
  const ramUsed = bytesGb(nativeHw?.ram_used) ?? hostRamUsed;
  const diskRead = useStore(s => tenth(s.monitor?.hardware?.diskReadGbs));
  const vramTotal = bytesGb(nativeHw?.gpu_mem_total) ?? props.vramAllGb ?? props.vramGb;
  const live: PcLive = {
    vramTotalGb: vramTotal,
    freeVramGb: vramUsed !== null && vramTotal > 0 ? Math.max(0, Math.round((vramTotal - vramUsed) * 10) / 10) : null,
    freeRamGb: ramUsed !== null && props.ramGb ? Math.max(0, Math.round((props.ramGb - ramUsed) * 10) / 10) : null,
    diskReadGbs: diskRead,
  };
  return live;
}

export function ChatMemory() {
  const hw = useNative()?.hardware;
  useMonitorRefresh();
  if (!hw) return null;
  const total = (hw.gpus ?? []).filter(g => g.usable !== false).reduce((sum, g) => sum + g.vram_gb, 0);
  return <LiveMemory vramGb={total} ramGb={hw.ram_gb ?? null}/>;
}

export function LiveMemory(props: Memory) {
  const live = useReadings(props);
  return <div className="studio-memory">
    <Meter label="VRAM" free={live.freeVramGb} total={live.vramTotalGb}/>
    <Meter label="RAM" free={live.freeRamGb} total={props.ramGb}/>
  </div>;
}

function Meter({ label, free, total }: { label: string; free: number | null; total?: number | null }) {
  if (!total) return null;
  const title = tr('{0} free', [label]);
  const text = (free?.toLocaleString(localeTag()) ?? '—') + ' / ' + tenth(total)?.toLocaleString(localeTag()) + ' GB';
  return <div className="studio-meter" role="group" aria-label={title + ' ' + text} title={title + ' · ' + text} data-low={free !== null && free < total * .1 || undefined}>
    <div><Icon name={label === 'VRAM' ? 'gpu' : 'memory'} size={15}/><span>{title}</span><b>{text}</b></div>
    <div className="studio-track"><i style={{ transform: `scaleX(${Math.min(1, (free ?? 0) / total)})` }}/></div>
  </div>;
}
