import { type ReactNode } from 'react';
import { tr } from '../lib/i18n';
import { href, useLocation } from '../lib/router';
import { setNavOpen, useStore } from '../lib/store';
import { useNative } from '../lib/native';
import { Brand } from './Brand';
import { Icon, IconBtn, type IconName } from './ui';

export function StudioHeader() {
    const native = useNative();
    const manager = useLocation().param === 'manage';
    const open = useStore(s => s.navOpen);
    const cards = native?.hardware?.gpus?.filter(g => g.usable !== false) ?? [];
    const gpu = cards.find(g => g.index === native?.instances[0]?.gpus[0]) ?? cards[0];
    return <header className="studio-head">
        <IconBtn name="panel" title={tr(open ? 'Hide sidebar' : 'Open navigation')} onClick={() => setNavOpen(!open)}/>
        <Brand variant="lockup" height={25}/>
        <nav>
            <a href={href('chat')}><Icon name="chat" size={16}/>{tr('Chat')}</a>
            <a href={href('models')} aria-current={manager ? undefined : "page"}><Icon name="models" size={16}/>{tr('Models')}</a>
            {native && <a href={href('models','manage')} aria-current={manager ? 'page' : undefined}><Icon name="folder" size={16}/>{tr('Manage models')}</a>}
        </nav>
        {gpu && <a className="studio-gpu" href={href('monitor')} title={gpu.name}>{gpu.name}</a>}
    </header>;
}

export function StudioSection({ icon, label, value, children }: {
    icon: IconName; label: string; value?: string; children: ReactNode;
}) {
    return <details className="studio-section">
        <summary><Icon name={icon} size={17}/>{label}<span title={value}>{value}</span><Icon name="chevron" size={14}/></summary>
        <div className="studio-content">{children}</div>
    </details>;
}
