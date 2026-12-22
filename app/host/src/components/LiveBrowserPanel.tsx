import { useCallback, useEffect, useMemo, useRef, useState, type ClipboardEvent, type KeyboardEvent, type MouseEvent, type PointerEvent } from 'react';
import { tr } from '../lib/i18n';
import type { PreviewArtifact } from '../lib/artifacts';
import { interactBrowser, setBrowserViewport, subscribeBrowserFrame, type BrowserViewState } from '../lib/browser-view';
import { Dialog, Icon, IconBtn } from './ui';

const IGNORED_KEYS = new Set(['Shift', 'Control', 'Alt', 'Meta', 'CapsLock', 'NumLock', 'ScrollLock', 'AltGraph', 'Dead', 'Process']);
const SPECIAL_KEYS = new Set([
  'Enter', 'Tab', 'Escape', 'Backspace', 'Delete',
  'Home', 'End', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
  'PageUp', 'PageDown', ' ',
]);
const ACCEL_KEYS = new Set(['a', 'c', 'x', 'z', 'y']);

function eventModifiers(e: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): number {
  return (e.altKey ? 1 : 0) | (e.ctrlKey ? 2 : 0) | (e.metaKey ? 4 : 0) | (e.shiftKey ? 8 : 0);
}

function pointerButton(button: number): 'left' | 'middle' | 'right' {
  if (button === 2) return 'right';
  if (button === 1) return 'middle';
  return 'left';
}

function formatAddress(view: BrowserViewState): { icon: 'search' | 'file' | 'shield'; text: string } {
  const raw = view.displayUrl || view.url || '';
  if (raw.startsWith('search://')) {
    return { icon: 'search', text: raw.slice('search://'.length) };
  }
  if (view.isLocalStage) {
    return { icon: 'file', text: raw || view.title || 'Preview.html' };
  }
  try {
    const parsed = new URL(raw);
    const cleanHost = parsed.hostname.replace(/^www\./, '');
    const path = parsed.pathname === '/' ? '' : parsed.pathname;
    return { icon: 'shield', text: `${cleanHost}${path}`.slice(0, 64) };
  } catch {
    return { icon: 'shield', text: raw.slice(0, 64) || view.title };
  }
}

export function LiveBrowserPanel({
  view,
  inline,
  onOpenHtmlPreview,
  onClose,
}: {
  view: BrowserViewState;
  inline: boolean;
  onOpenHtmlPreview: (artifact: PreviewArtifact) => void;
  onClose: () => void;
}) {
  const stageRef = useRef<HTMLDivElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const lastMoveAtRef = useRef(0);
  const [box, setBox] = useState({ width: 0, height: 0 });
  const [stepsOpen, setStepsOpen] = useState(false);
  const [switchingVp, setSwitchingVp] = useState(false);
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(entries => {
      const r = entries[0]?.contentRect;
      if (r) setBox({ width: r.width, height: r.height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [inline, view.sessionId]);

  const geometry = useMemo(() => {
    const vw = Math.max(1, view.viewport.width || 1280);
    const vh = Math.max(1, view.viewport.height || 800);
    if (!box.width || !box.height) return { scale: 1, ox: 0, oy: 0, rw: vw, rh: vh };
    const pad = 20;
    const availW = Math.max(120, box.width - pad * 2);
    const availH = Math.max(120, box.height - pad * 2);
    const scale = Math.min(availW / vw, availH / vh);
    const rw = Math.round(vw * scale);
    const rh = Math.round(vh * scale);
    const ox = Math.round((box.width - rw) / 2);
    const oy = Math.round((box.height - rh) / 2);
    return { scale, ox, oy, rw, rh };
  }, [box.width, box.height, view.viewport.width, view.viewport.height]);

  const addr = formatAddress(view);
  const statusText = view.status === 'inspecting'
    ? tr('Inspecting')
    : view.status === 'updating'
      ? tr('Updating')
      : tr('Browsing');

  const cursorX = Math.round(view.cursor.x * geometry.scale);
  const cursorY = Math.round(view.cursor.y * geometry.scale);
  const flipTagLeft = cursorX > geometry.rw * 0.62;
  const flipTagUp = cursorY > geometry.rh * 0.76;

  const cursorElRef = useRef<HTMLDivElement>(null);
  const motionRef = useRef({
    rx: 48,
    ry: 36,
    ready: false,
    fromX: 48,
    fromY: 36,
    ctrlX: 48,
    ctrlY: 36,
    toX: 48,
    toY: 36,
    startAt: 0,
    duration: 520,
    arcSign: 1,
  });

  useEffect(() => {
    motionRef.current.ready = false;
  }, [view.sessionId]);

  useEffect(() => {
    const el = cursorElRef.current;
    if (!el || !view.cursor.visible) return;
    const reduced =
      (typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches) ||
      document.documentElement.dataset.motion === 'reduced';
    const m = motionRef.current;
    if (!m.ready) {
      m.rx = Math.max(16, Math.round(geometry.rw * 0.16));
      m.ry = Math.max(16, Math.round(geometry.rh * 0.14));
      m.ready = true;
    }
    if (reduced) {
      m.rx = cursorX;
      m.ry = cursorY;
      m.toX = cursorX;
      m.toY = cursorY;
      el.style.transform = `translate3d(${cursorX}px, ${cursorY}px, 0)`;
      return;
    }
    const dx = cursorX - m.rx;
    const dy = cursorY - m.ry;
    const dist = Math.hypot(dx, dy);
    if (dist < 1.5) {
      m.rx = cursorX;
      m.ry = cursorY;
      el.style.transform = `translate3d(${cursorX}px, ${cursorY}px, 0)`;
      return;
    }
    m.arcSign *= -1;
    const perp = Math.min(34, dist * 0.18) * m.arcSign;
    m.fromX = m.rx;
    m.fromY = m.ry;
    m.ctrlX = (m.rx + cursorX) * 0.5 + (-dy / dist) * perp;
    m.ctrlY = (m.ry + cursorY) * 0.5 + (dx / dist) * perp;
    m.toX = cursorX;
    m.toY = cursorY;
    m.duration = Math.max(360, Math.min(680, Math.round(310 + dist * 0.95)));
    m.startAt = performance.now();

    let raf = 0;
    const step = (now: number) => {
      const rawT = Math.min(1, Math.max(0, (now - m.startAt) / m.duration));
      const t = rawT < 0.5 ? 4 * rawT * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 3) / 2;
      const inv = 1 - t;
      const nx = inv * inv * m.fromX + 2 * inv * t * m.ctrlX + t * t * m.toX;
      const ny = inv * inv * m.fromY + 2 * inv * t * m.ctrlY + t * t * m.toY;
      m.rx = nx;
      m.ry = ny;
      if (cursorElRef.current) {
        cursorElRef.current.style.transform = `translate3d(${nx.toFixed(1)}px, ${ny.toFixed(1)}px, 0)`;
      }
      if (rawT < 1) {
        raf = requestAnimationFrame(step);
      }
    };
    el.style.transform = `translate3d(${m.rx.toFixed(1)}px, ${m.ry.toFixed(1)}px, 0)`;
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [cursorX, cursorY, view.cursor.visible, geometry.rw, geometry.rh]);

  const latestStep = view.steps.at(-1) ?? null;
  const interactive = Boolean(view.active && view.frame);
  const tabs = view.tabs ?? [];

  // Direct DOM frame updates bypass React reconciliation so live 30-40fps streaming never re-renders Chat.
  useEffect(() => {
    if (!view.sessionId) return;
    return subscribeBrowserFrame(view.sessionId, frame => {
      if (imgRef.current) imgRef.current.src = frame;
    });
  }, [view.sessionId]);

  const toViewportPoint = useCallback((clientX: number, clientY: number) => {
    const el = imgRef.current ?? viewportRef.current;
    const vw = Math.max(1, view.viewport.width || 1280);
    const vh = Math.max(1, view.viewport.height || 800);
    if (!el) return { x: 0, y: 0 };
    const rect = el.getBoundingClientRect();
    if (!rect.width || !rect.height) return { x: 0, y: 0 };
    return {
      x: Math.max(0, Math.min(vw, Math.round(((clientX - rect.left) / rect.width) * vw))),
      y: Math.max(0, Math.min(vh, Math.round(((clientY - rect.top) / rect.height) * vh))),
    };
  }, [view.viewport.width, view.viewport.height]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el || !interactive) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const pt = toViewportPoint(e.clientX, e.clientY);
      interactBrowser(view.sessionId, {
        type: 'wheel',
        x: pt.x,
        y: pt.y,
        deltaX: Math.round(e.deltaX),
        deltaY: Math.round(e.deltaY),
        modifiers: eventModifiers(e),
      });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [interactive, view.sessionId, toViewportPoint]);

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (!interactive) return;
    e.currentTarget.focus({ preventScroll: true });
    if (e.button === 0 || e.button === 1 || e.button === 2) {
      try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    }
    const pt = toViewportPoint(e.clientX, e.clientY);
    interactBrowser(view.sessionId, {
      type: 'mousedown',
      x: pt.x,
      y: pt.y,
      button: pointerButton(e.button),
      buttons: e.buttons || 1,
      clickCount: Math.max(1, Math.min(3, e.detail || 1)),
      modifiers: eventModifiers(e),
    });
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!interactive || e.buttons === 0) return;
    const now = performance.now();
    if (now - lastMoveAtRef.current < 36) return;
    lastMoveAtRef.current = now;
    const pt = toViewportPoint(e.clientX, e.clientY);
    interactBrowser(view.sessionId, {
      type: 'mousemove',
      x: pt.x,
      y: pt.y,
      button: (e.buttons & 1) ? 'left' : (e.buttons & 2) ? 'right' : 'middle',
      buttons: e.buttons,
      modifiers: eventModifiers(e),
    });
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!interactive) return;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch { /* ignore */ }
    const pt = toViewportPoint(e.clientX, e.clientY);
    interactBrowser(view.sessionId, {
      type: 'mouseup',
      x: pt.x,
      y: pt.y,
      button: pointerButton(e.button),
      clickCount: Math.max(1, Math.min(3, e.detail || 1)),
      modifiers: eventModifiers(e),
    });
  };

  const handleContextMenu = (e: MouseEvent<HTMLDivElement>) => {
    if (interactive) e.preventDefault();
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!interactive) return;
    if (e.nativeEvent.isComposing || IGNORED_KEYS.has(e.key)) return;
    const hasAccel = (e.ctrlKey || e.metaKey) && !e.altKey;
    // Let native paste fire so onPaste sends clipboard text via CDP Input.insertText.
    if (hasAccel && e.key.toLowerCase() === 'v') return;
    const modifiers = eventModifiers(e);
    if (SPECIAL_KEYS.has(e.key) || (hasAccel && ACCEL_KEYS.has(e.key.toLowerCase()))) {
      e.preventDefault();
      e.stopPropagation();
      interactBrowser(view.sessionId, {
        type: 'key',
        key: e.key === ' ' ? 'Space' : e.key,
        code: e.code,
        keyCode: e.keyCode,
        modifiers,
      });
      return;
    }
    if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      e.stopPropagation();
      interactBrowser(view.sessionId, { type: 'text', text: e.key });
    }
  };

  const handlePaste = (e: ClipboardEvent<HTMLDivElement>) => {
    if (!interactive) return;
    const text = e.clipboardData?.getData('text') ?? '';
    if (!text) return;
    e.preventDefault();
    e.stopPropagation();
    interactBrowser(view.sessionId, { type: 'text', text });
  };

  const switchPreset = async (preset: 'desktop' | 'mobile') => {
    if (switchingVp || view.viewport.preset === preset) return;
    setSwitchingVp(true);
    try {
      await setBrowserViewport(view.sessionId, preset);
    } finally {
      setSwitchingVp(false);
    }
  };

  const openInCodePreview = () => {
    if (!view.stageHtml) return;
    onOpenHtmlPreview({
      id: `visual-html:${view.sessionId}`,
      title: view.title.endsWith('.html') ? view.title : `${view.title || 'Design'}.html`,
      kind: 'website',
      content: view.stageHtml,
    });
  };

  const body = (
    <div id="browser-content" className="vb-panel">
      <div className="vb-chrome">
        <span className="vb-status" data-tone={view.status}>
          <i className="vb-status__dot" aria-hidden="true"/>
          <span>{statusText}</span>
        </span>
        <div className="vb-address" title={view.displayUrl || view.url}>
          <Icon name={addr.icon} size={13}/>
          <span>{addr.text}</span>
        </div>
        <div className="vb-controls">
          {!view.isLocalStage && interactive ? (
            <>
              <button
                type="button"
                className="st-btn st-btn--icon vb-nav-btn"
                title={tr('Back')}
                aria-label={tr('Back')}
                onClick={() => interactBrowser(view.sessionId, { type: 'back' })}
              >
                <Icon name="chevron" size={14} className="vb-nav-back"/>
              </button>
              <IconBtn name="refresh" size={14} title={tr('Refresh')} onClick={() => interactBrowser(view.sessionId, { type: 'reload' })}/>
            </>
          ) : null}
          <div className="vb-vp-seg" role="group" aria-label={tr('Browser')}>
            <button
              type="button"
              className="vb-vp-btn"
              data-active={view.viewport.preset !== 'mobile' || undefined}
              disabled={switchingVp}
              onClick={() => void switchPreset('desktop')}
              title={`${tr('Desktop')} (1280×800)`}
            >
              {tr('Desktop')}
            </button>
            <button
              type="button"
              className="vb-vp-btn"
              data-active={view.viewport.preset === 'mobile' || undefined}
              disabled={switchingVp}
              onClick={() => void switchPreset('mobile')}
              title={`${tr('Mobile')} (390×844)`}
            >
              {tr('Mobile')}
            </button>
          </div>
          {view.isLocalStage && view.stageHtml ? (
            <button type="button" className="vb-open-code" onClick={openInCodePreview} title={tr('Open in Preview')}>
              <Icon name="file" size={13}/>
              <span>{tr('Open in Preview')}</span>
            </button>
          ) : null}
          {!inline ? <IconBtn name="x" size={16} title={tr('Close browser')} onClick={onClose}/> : null}
        </div>
      </div>

      {tabs.length > 1 ? (
        <div className="vb-tabs" role="tablist" aria-label={tr('Browser')}>
          {tabs.map((tab, idx) => {
            const activeTab = tab.id === view.activeTabId;
            let label = tab.title;
            if (!label || label === 'about:blank') {
              try {
                label = tab.url && tab.url !== 'about:blank' ? new URL(tab.url).hostname.replace(/^www\./, '') : `${tr('Browser')} ${idx + 1}`;
              } catch {
                label = `${tr('Browser')} ${idx + 1}`;
              }
            }
            return (
              <div key={tab.id} className="vb-tab" data-active={activeTab || undefined}>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab}
                  className="vb-tab__btn"
                  title={tab.url || label}
                  onClick={() => interactBrowser(view.sessionId, { type: 'switchTab', targetId: tab.id })}
                >
                  <span>{label}</span>
                </button>
                <button
                  type="button"
                  className="vb-tab__close"
                  title={tr('Close')}
                  aria-label={tr('Close')}
                  onClick={e => {
                    e.stopPropagation();
                    interactBrowser(view.sessionId, { type: 'closeTab', targetId: tab.id });
                  }}
                >
                  <Icon name="x" size={11}/>
                </button>
              </div>
            );
          })}
        </div>
      ) : null}

      <div className="vb-stage" ref={stageRef}>
        <div
          ref={viewportRef}
          className="vb-viewport"
          tabIndex={interactive ? 0 : -1}
          role={interactive ? 'application' : undefined}
          aria-label={interactive ? tr('Live Browser') : undefined}
          data-mobile={view.viewport.preset === 'mobile' || undefined}
          data-interactive={interactive || undefined}
          data-focused={focused || undefined}
          style={{ width: geometry.rw, height: geometry.rh, left: geometry.ox, top: geometry.oy }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onContextMenu={handleContextMenu}
          onKeyDown={handleKeyDown}
          onPaste={handlePaste}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
        >
          {view.frame ? (
            <img ref={imgRef} className="vb-frame" src={view.frame} alt={view.title} draggable={false}/>
          ) : (
            <div className="vb-empty">
              <Icon name="computer" size={22}/>
              <span>{tr('Starting browser…')}</span>
            </div>
          )}

          {view.highlight ? (
            <div
              className="vb-highlight"
              data-tone={view.highlight.tone ?? 'inspect'}
              style={{
                transform: `translate3d(${Math.round(view.highlight.x * geometry.scale)}px, ${Math.round(view.highlight.y * geometry.scale)}px, 0)`,
                width: Math.max(12, Math.round(view.highlight.width * geometry.scale)),
                height: Math.max(12, Math.round(view.highlight.height * geometry.scale)),
              }}
            />
          ) : null}

          {view.cursor.visible ? (
            <div
              ref={cursorElRef}
              className="vb-cursor"
              data-clicking={view.cursor.clicking || undefined}
              aria-hidden="true"
            >
              <span className="vb-cursor__halo"/>
              {view.cursor.clickSeq > 0 ? (
                <span key={view.cursor.clickSeq} className="vb-cursor__ripple"/>
              ) : null}
              <svg className="vb-cursor__arrow" width="20" height="20" viewBox="0 0 24 24" fill="none">
                <path
                  d="M4.5 3.2L19.4 10.6C20.3 11.05 20.15 12.4 19.15 12.65L13.1 14.15L10.35 19.85C9.9 20.8 8.5 20.6 8.3 19.55L4.5 3.2Z"
                  fill="#0f172a"
                  stroke="#ffffff"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
              </svg>
              {view.cursor.label ? (
                <span className="vb-cursor__tag" data-flip={flipTagLeft || undefined} data-flip-y={flipTagUp || undefined}>
                  {view.cursor.label}
                </span>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>

      {latestStep ? (
        <div className="vb-footer">
          <button
            type="button"
            className="vb-footer__bar"
            aria-expanded={stepsOpen}
            onClick={() => setStepsOpen(v => !v)}
          >
            <Icon name="activity" size={13}/>
            <span className="vb-footer__latest">{latestStep.label}</span>
            <span className="vb-footer__count">{view.steps.length}</span>
            <Icon name="chevron" size={13} className={stepsOpen ? 'vb-footer__chev is-open' : 'vb-footer__chev'}/>
          </button>
          {stepsOpen ? (
            <ol className="vb-steps" aria-label={tr('Recent steps')}>
              {view.steps.map(step => (
                <li key={step.id} className="vb-steps__item">
                  <span className="vb-steps__label">{step.label}</span>
                  {step.detail ? <span className="vb-steps__detail">{step.detail}</span> : null}
                </li>
              ))}
            </ol>
          ) : null}
        </div>
      ) : null}
    </div>
  );

  if (!inline) {
    return (
      <Dialog open onClose={onClose} title={tr('Live Browser')}>
        {body}
      </Dialog>
    );
  }

  return <aside className="context context--browser" aria-label={tr('Live Browser')}>{body}</aside>;
}
