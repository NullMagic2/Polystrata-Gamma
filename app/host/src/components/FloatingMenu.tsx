import { PickerSearch, NoMatches, type SearchField } from './PickerSearch';
import { tr } from '../lib/i18n';
import { useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { measureFrame, placeAnchored } from '../lib/overlay-place';
export function FloatingMenu({ anchor, title, onClose, children, width = 232, side = false, search }: {
    anchor: HTMLElement | null;
    title: string;
    onClose: () => void;
    children: React.ReactNode;
    width?: number;
    side?: boolean;
    search?: SearchField & { empty: boolean };
}) {
    const ref = useRef<HTMLDivElement>(null);
    const searchable = !!search;
    const restoreFocus = useRef(true);
    const [placed, setPlaced] = useState<{ left: number; top: number; maxWidth?: number; maxHeight?: number }>({ left: 12, top: 12 });
    useLayoutEffect(() => {
        restoreFocus.current = true;
        // Placed in visual pixels and written in the page's own pixels (lib/overlay-place.ts): the page may be scaled by "Interface size" (#4653).
        const place = () => {
            const el = ref.current;
            const { scale, viewport } = measureFrame();
            const rect = anchor?.getBoundingClientRect();
            const natural = el ? Math.max(el.getBoundingClientRect().height, el.scrollHeight * scale) : 200 * scale;
            const home = { left: 12, top: 12, right: 12, bottom: 12 };
            const p = placeAnchored({ anchor: rect ?? home, size: { width: width * scale, height: searchable ? Math.min(natural, 450 * scale) : natural }, viewport, scale, side });
            setPlaced({ left: p.left, top: p.top, maxWidth: p.maxWidth, maxHeight: searchable ? Math.min(450, p.maxHeight) : p.maxHeight });
        };
        place();
        if (searchable) ref.current?.querySelector('input')?.focus({ preventScroll: true });
        else ref.current?.querySelector<HTMLElement>('[role="menuitem"]:not(:disabled), [role="menuitemradio"]:not(:disabled)')?.focus();
        const resize = new ResizeObserver(place);
        if (ref.current)
            resize.observe(ref.current);
        const outside = (e: PointerEvent) => { if (!ref.current?.contains(e.target as Node) && !anchor?.contains(e.target as Node)) {
            // Clicking directly into another control (e.g., chat input) must keep focus there instead of yanking it back to the trigger.
            restoreFocus.current = false;
            onClose();
        } };
        document.addEventListener('pointerdown', outside, true);
        window.addEventListener('resize', place);
        window.addEventListener('scroll', place, true);
        return () => {
            resize.disconnect();
            document.removeEventListener('pointerdown', outside, true);
            window.removeEventListener('resize', place);
            window.removeEventListener('scroll', place, true);
            if (restoreFocus.current && anchor?.isConnected)
                anchor.focus({ preventScroll: true });
        };
    }, [anchor, width, side, searchable]);
    useLayoutEffect(() => {
        if (searchable && ref.current) ref.current.scrollTop = 0;
    }, [search?.query, searchable]);
    return createPortal(<div className={search ? "menu picker-panel" : "menu"} role={search ? "group" : "menu"} aria-label={tr(title)} ref={ref} style={{ ...placed, zIndex: anchor?.closest('[role="dialog"]') ? 'var(--layer-dialog-popover)' : 'var(--layer-popover)', width, maxWidth: placed.maxWidth ?? 'calc(100dvw - 24px)', maxHeight: placed.maxHeight ?? 'calc(100dvh - 24px)', overflowY: 'auto' }} onKeyDown={e => {
            if (e.nativeEvent.isComposing) return;
            const input = ref.current?.querySelector('input');
            const editing = input && e.target === input;
            const nodes = Array.from(ref.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not(:disabled), [role="menuitemradio"]:not(:disabled)') ?? []).filter(node => node.getClientRects().length);
            const at = nodes.indexOf(document.activeElement as HTMLElement);
            if (['Escape', 'Tab'].includes(e.key)) {
                e.preventDefault();
                e.stopPropagation();
                onClose();
            }
            if (editing && (e.key === 'Home' || e.key === 'End')) return;
            if (editing && e.key === 'Enter') {
                e.preventDefault();
                e.stopPropagation();
                if (search?.query.trim() && !search.empty) nodes.find(node => !node.matches('.model-picker-manage, .version-foot__btn, .run-settings-action'))?.click();
                return;
            }
            if (['ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) {
                e.preventDefault();
                if (searchable && at === 0 && e.key === 'ArrowUp') { input?.focus(); return; }
                if (editing && e.key === 'ArrowUp') { nodes.at(-1)?.focus(); return; }
                nodes[e.key === 'Home' ? 0 : e.key === 'End' ? nodes.length - 1 : (at + (e.key === 'ArrowDown' ? 1 : -1) + nodes.length) % nodes.length]?.focus();
            }
        }}>
        {search ? <>
            <PickerSearch {...search}/>
            {search.empty && <NoMatches/>}
            <div role="menu" aria-label={tr(title)} className="picker-options">{children}</div>
        </> : children}
    </div>, document.body);
}
