import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';

export interface BrowserViewport {
  width: number;
  height: number;
  preset: 'desktop' | 'tablet' | 'mobile' | 'custom';
}

export interface BrowserCursor {
  x: number;
  y: number;
  visible: boolean;
  label: string | null;
  clicking: boolean;
  clickSeq: number;
}

export interface BrowserHighlight {
  x: number;
  y: number;
  width: number;
  height: number;
  label?: string;
  tone?: 'inspect' | 'warn' | 'ok';
}

export interface BrowserStep {
  id: string;
  at: number;
  kind: string;
  label: string;
  detail?: string;
}

export interface BrowserTab {
  id: string;
  title: string;
  url: string;
}

export interface BrowserNativeSignIn {
  active: boolean;
  browserName: string;
  returnUrl: string | null;
  startedAt: number;
}

export interface BrowserViewState {
  sessionId: string;
  active: boolean;
  status: 'browsing' | 'inspecting' | 'updating' | 'idle' | 'native-signin';
  url: string;
  displayUrl: string;
  title: string;
  isLocalStage: boolean;
  isStartPage?: boolean;
  persistent?: boolean;
  nativeSignIn?: BrowserNativeSignIn | null;
  stageHtml: string | null;
  viewport: BrowserViewport;
  cursor: BrowserCursor;
  highlight: BrowserHighlight | null;
  tabs?: BrowserTab[];
  activeTabId?: string | null;
  steps: BrowserStep[];
  consoleErrors: string[];
  updatedAt: number;
  frame?: string | null;
}

export type BrowserInteractInput =
  | {
      type: 'click' | 'mousedown' | 'mouseup' | 'mousemove';
      x: number;
      y: number;
      button?: 'left' | 'middle' | 'right';
      buttons?: number;
      clickCount?: number;
      modifiers?: number;
    }
  | { type: 'wheel'; x: number; y: number; deltaX: number; deltaY: number; modifiers?: number }
  | { type: 'text'; text: string }
  | { type: 'key'; key: string; code?: string; keyCode?: number; modifiers?: number }
  | { type: 'switchTab' | 'closeTab'; targetId: string }
  | { type: 'navigate'; url: string }
  | { type: 'newTab'; url?: string }
  | { type: 'back' | 'forward' | 'reload' };

const views = new Map<string, BrowserViewState>();
const fetched = new Set<string>();
const listeners = new Set<() => void>();
const frameListeners = new Map<string, Set<(frame: string) => void>>();
const interactQueues = new Map<string, { items: BrowserInteractInput[]; running: boolean }>();

function notify() {
  for (const fn of listeners) fn();
}

function notifyFrame(sessionId: string, frame: string) {
  const subs = frameListeners.get(sessionId);
  if (!subs) return;
  for (const fn of subs) fn(frame);
}

export function subscribeBrowserFrame(sessionId: string, fn: (frame: string) => void): () => void {
  let set = frameListeners.get(sessionId);
  if (!set) {
    set = new Set();
    frameListeners.set(sessionId, set);
  }
  set.add(fn);
  return () => {
    const cur = frameListeners.get(sessionId);
    if (!cur) return;
    cur.delete(fn);
    if (cur.size === 0) frameListeners.delete(sessionId);
  };
}

export function applyBrowserFrameEvent(raw: unknown): void {
  if (!raw || typeof raw !== 'object') return;
  const incoming = raw as { sessionId?: unknown; frame?: unknown };
  const sid = typeof incoming.sessionId === 'string' ? incoming.sessionId : '';
  const frame = typeof incoming.frame === 'string' ? incoming.frame : '';
  if (!sid || !frame) return;
  const prev = views.get(sid);
  if (prev && prev.active) {
    const hadFrame = Boolean(prev.frame);
    prev.frame = frame;
    if (!hadFrame) {
      views.set(sid, { ...prev, frame });
      notify();
    }
  }
  notifyFrame(sid, frame);
}

async function drainInteractQueue(sessionId: string): Promise<void> {
  const q = interactQueues.get(sessionId);
  if (!q || q.running) return;
  q.running = true;
  try {
    while (q.items.length > 0) {
      const next = q.items.shift()!;
      try {
        const res = await api.post<{ state: BrowserViewState | null }>('/api/visual-browser/interact', {
          sessionId,
          ...next,
        });
        if (res?.state && (next.type === 'switchTab' || next.type === 'closeTab' || next.type === 'newTab' || next.type === 'navigate' || next.type === 'back' || next.type === 'forward' || next.type === 'reload')) {
          applyBrowserViewEvent(res.state);
        }
      } catch {
        /* ignore transient interaction errors if browser closed */
      }
    }
  } finally {
    q.running = false;
    if (q.items.length === 0) interactQueues.delete(sessionId);
  }
}

export function interactBrowser(sessionId: string, input: BrowserInteractInput): void {
  if (!sessionId) return;
  let q = interactQueues.get(sessionId);
  if (!q) {
    q = { items: [], running: false };
    interactQueues.set(sessionId, q);
  }
  const prev = q.items.at(-1);
  if (prev && prev.type === 'text' && input.type === 'text') {
    prev.text += input.text;
  } else if (prev && prev.type === 'mousemove' && input.type === 'mousemove') {
    q.items[q.items.length - 1] = input;
  } else if (prev && prev.type === 'wheel' && input.type === 'wheel') {
    prev.deltaX += input.deltaX;
    prev.deltaY += input.deltaY;
    prev.x = input.x;
    prev.y = input.y;
  } else {
    q.items.push(input);
  }
  void drainInteractQueue(sessionId);
}

export function browserTabId(sessionId: string): string {
  return `browser:${sessionId}`;
}

export function applyBrowserViewEvent(raw: unknown): void {
  if (!raw || typeof raw !== 'object') return;
  const incoming = raw as Partial<BrowserViewState>;
  const sid = typeof incoming.sessionId === 'string' ? incoming.sessionId : '';
  if (!sid) return;
  const prev = views.get(sid);
  const active = incoming.active === true;
  const next: BrowserViewState = {
    sessionId: sid,
    active,
    status: incoming.status ?? prev?.status ?? 'browsing',
    url: typeof incoming.url === 'string' ? incoming.url : (prev?.url ?? ''),
    displayUrl: typeof incoming.displayUrl === 'string' ? incoming.displayUrl : (prev?.displayUrl ?? ''),
    title: typeof incoming.title === 'string' ? incoming.title : (prev?.title ?? 'Live Browser'),
    isLocalStage: typeof incoming.isLocalStage === 'boolean' ? incoming.isLocalStage : (prev?.isLocalStage ?? false),
    isStartPage: typeof incoming.isStartPage === 'boolean' ? incoming.isStartPage : (prev?.isStartPage ?? false),
    persistent: typeof incoming.persistent === 'boolean' ? incoming.persistent : (prev?.persistent ?? false),
    nativeSignIn: active
      ? (incoming.nativeSignIn !== undefined ? incoming.nativeSignIn : (prev?.nativeSignIn ?? null))
      : null,
    stageHtml: active ? (incoming.stageHtml !== undefined ? incoming.stageHtml : (prev?.stageHtml ?? null)) : null,
    viewport: incoming.viewport ?? prev?.viewport ?? { width: 1280, height: 800, preset: 'desktop' },
    cursor: incoming.cursor ?? prev?.cursor ?? { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
    highlight: active ? (incoming.highlight !== undefined ? incoming.highlight : (prev?.highlight ?? null)) : null,
    tabs: active ? (Array.isArray(incoming.tabs) ? incoming.tabs : (prev?.tabs ?? [])) : [],
    activeTabId: active ? (incoming.activeTabId !== undefined ? incoming.activeTabId : (prev?.activeTabId ?? null)) : null,
    steps: Array.isArray(incoming.steps) ? incoming.steps : (prev?.steps ?? []),
    consoleErrors: Array.isArray(incoming.consoleErrors) ? incoming.consoleErrors : (prev?.consoleErrors ?? []),
    updatedAt: typeof incoming.updatedAt === 'number' ? incoming.updatedAt : Date.now(),
    frame: active ? (typeof incoming.frame === 'string' && incoming.frame ? incoming.frame : prev?.frame ?? null) : null,
  };
  views.set(sid, next);
  fetched.add(sid);
  if (active && typeof incoming.frame === 'string' && incoming.frame) {
    notifyFrame(sid, incoming.frame);
  }
  notify();
}

export function useBrowserView(sessionId: string | undefined): BrowserViewState | null {
  const view = useSyncExternalStore(
    fn => { listeners.add(fn); return () => listeners.delete(fn); },
    () => (sessionId ? views.get(sessionId) ?? null : null),
    () => null,
  );

  useEffect(() => {
    if (!sessionId || fetched.has(sessionId)) return;
    fetched.add(sessionId);
    api.get<{ state: BrowserViewState | null }>(`/api/visual-browser/state?sessionId=${encodeURIComponent(sessionId)}`)
      .then(res => { if (res?.state) applyBrowserViewEvent(res.state); })
      .catch(() => { /* optional state probe */ });
  }, [sessionId]);

  return view;
}

export async function setBrowserViewport(sessionId: string, preset: 'desktop' | 'tablet' | 'mobile'): Promise<void> {
  const res = await api.post<{ state: BrowserViewState | null }>('/api/visual-browser/viewport', { sessionId, preset });
  if (res?.state) applyBrowserViewEvent(res.state);
}

export function hasActiveBrowserView(sessionId: string): boolean {
  return views.get(sessionId)?.active === true;
}

export function forgetBrowserView(sessionId: string): void {
  const had = views.delete(sessionId);
  fetched.delete(sessionId);
  interactQueues.delete(sessionId);
  if (had) notify();
}

export function getBrowserViewState(sessionId: string): BrowserViewState | null {
  return views.get(sessionId) ?? null;
}

export async function openAutomationBrowser(sessionId: string, url?: string): Promise<BrowserViewState | null> {
  const res = await api.post<{ state: BrowserViewState | null }>('/api/visual-browser/open', {
    sessionId,
    ...(url ? { url } : {}),
  });
  if (res?.state) applyBrowserViewEvent(res.state);
  return res?.state ?? null;
}

export async function openNativeBrowserSignIn(sessionId: string, url?: string): Promise<BrowserViewState | null> {
  const res = await api.post<{ state: BrowserViewState | null }>('/api/visual-browser/native-signin', {
    sessionId,
    ...(url ? { url } : {}),
  });
  if (res?.state) applyBrowserViewEvent(res.state);
  return res?.state ?? null;
}

export async function finishNativeBrowserSignIn(sessionId: string): Promise<BrowserViewState | null> {
  const res = await api.post<{ state: BrowserViewState | null }>('/api/visual-browser/native-signin/finish', {
    sessionId,
  });
  if (res?.state) applyBrowserViewEvent(res.state);
  return res?.state ?? null;
}

export async function clearAutomationBrowserProfile(): Promise<void> {
  await api.post('/api/visual-browser/clear-profile', {});
  views.clear();
  fetched.clear();
  interactQueues.clear();
  notify();
}

export async function closeBrowserSession(sessionId: string): Promise<void> {
  forgetBrowserView(sessionId);
  await api.post('/api/visual-browser/close', { sessionId }).catch(() => undefined);
}
