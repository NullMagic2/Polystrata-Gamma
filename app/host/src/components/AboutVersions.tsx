import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { useStore } from '../lib/store';
import { useNative } from '../lib/native';
import { appVersionLabel, releaseVersionBadge } from '../lib/app-version';
import { shownEngineVersion } from '../lib/engine-version';

export function AboutVersions() {
    const native = useNative();
    const app = releaseVersionBadge(appVersionLabel(useStore(s => s.setup?.app.version), native?.version));
    const engineVersion = useStore(s => s.engine?.engine.version);
    const engine = shownEngineVersion(native, engineVersion);
    const [harnessVersion, setHarnessVersion] = useState<string | null>(null);
    useEffect(() => { let alive = true; api.get<{ harness?: { version?: string | null } }>('/api/agent/status').then(s => { if (alive) setHarnessVersion(s.harness?.version ?? null); }).catch(() => undefined); return () => { alive = false; }; }, []);
    return <p className="settings-about-version"><strong>{tr("PolyStrata")} {app ?? ''}</strong>{engine ? <span className="muted"> · {tr("Engine")} {engine}</span> : null}{harnessVersion ? <span className="muted"> · {tr("Harness")} {harnessVersion}</span> : null}<br/>Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya</p>;
}
