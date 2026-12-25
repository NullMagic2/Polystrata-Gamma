/**
 * Zero-dependency Chrome DevTools Protocol (CDP) controller for PolyStrata's Live Sidebar Visual Browser.
 *
 * Launches installed Chrome, Microsoft Edge, or Chromium headless (`--headless=new`), streams live
 * viewport frames (`Page.startScreencast` + explicit post-action captures), animates virtual cursor
 * movements and `@eN` element inspection highlights over SSE (`event: browser-view`), and hosts a
 * stateless sandboxed HTML stage so the assistant can visually inspect and iterate on websites and
 * local HTML deliverables right inside the right-hand sidebar.
 */

import { spawn, spawnSync } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, readlinkSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { request as httpRequest } from 'node:http';
import { homedir, hostname, tmpdir } from 'node:os';
import { extname, join, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { findBrowser } from './agent/browser-probe.mjs';
import { createDuckDuckGoSearch } from './web-search-ddg.mjs';
import {
  DESIGN_AUDIT_EXPRESSION,
  SNAPSHOT_EXPRESSION,
  formatDesignAuditForModel,
  formatSnapshotForModel,
  renderSearchResultsHtml,
  resolveRefExpression,
} from './visual-browser-snapshot.mjs';

export const VIEWPORT_PRESETS = Object.freeze({
  desktop: { width: 1280, height: 800, mobile: false, preset: 'desktop' },
  tablet: { width: 820, height: 1080, mobile: true, preset: 'tablet' },
  mobile: { width: 390, height: 844, mobile: true, preset: 'mobile' },
});

export const MAX_SESSIONS = 2;
export const SCREENCAST_IDLE_MS = 30_000;
export const FRAME_EMIT_MIN_INTERVAL_MS = 24;
export const TEMP_DIR_MAX_AGE_MS = 2 * 3600_000;
const IDLE_TTL_MS = 5 * 60 * 1000;
const PERSISTENT_IDLE_TTL_MS = 30 * 60 * 1000;

function renderAutomationStartHtml() {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Automation Browser</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0f172a;
    color: #e2e8f0;
    padding: 32px;
  }
  @media (prefers-color-scheme: light) {
    body { background: #f8fafc; color: #0f172a; }
    .card { background: #ffffff; border-color: #e2e8f0; box-shadow: 0 12px 32px rgba(15, 23, 42, 0.08); }
    .muted { color: #475569; }
    .step { background: #f1f5f9; border-color: #e2e8f0; }
    .badge { background: #e0f2fe; color: #0369a1; }
  }
  .card {
    max-width: 540px;
    width: 100%;
    padding: 32px;
    border-radius: 18px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(30, 41, 59, 0.85);
    box-shadow: 0 18px 44px rgba(0, 0, 0, 0.35);
  }
  .badge {
    display: inline-block;
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.16);
    color: #38bdf8;
    margin-bottom: 14px;
  }
  h1 { margin: 0 0 10px; font-size: 24px; font-weight: 650; letter-spacing: -0.02em; }
  p { margin: 0 0 22px; font-size: 15px; line-height: 1.55; }
  .muted { color: #94a3b8; }
  .steps { display: grid; gap: 10px; }
  .step {
    padding: 12px 14px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    background: rgba(15, 23, 42, 0.55);
    font-size: 14px;
    line-height: 1.45;
  }
  .step strong { display: block; margin-bottom: 2px; font-weight: 600; }
</style>
</head>
<body>
  <main class="card">
    <span class="badge">Persistent Session</span>
    <h1>Automation Browser</h1>
    <p class="muted">Sign in to your websites here so the assistant can inspect pages and act on your behalf. Cookies and logins stay saved on this computer.</p>
    <div class="steps">
      <div class="step"><strong>1. Enter a URL above</strong>Type any web address into the address bar and press Enter.</div>
      <div class="step"><strong>2. Sign in yourself</strong>Click and type directly here — or click <em>Sign in</em> in the top bar to open a real Chrome window for Google, passkeys, and 2FA.</div>
      <div class="step"><strong>3. Ask the assistant to continue</strong>Tell the assistant in chat to read or act on the page you opened.</div>
    </div>
  </main>
</body>
</html>`;
}
/** The first navigation of a browser that was just started also starts its renderer helper for the first time. On a cold machine (a new Chrome the system has not
 *  verified yet, a CI virtual machine with two busy cores) that takes far longer than any later navigation, so it gets a longer wait than the 20 s of an ordinary command. */
export const FIRST_NAVIGATE_TIMEOUT_MS = 75_000;

/** The browser's DevTools address from the `DevToolsActivePort` file in its profile folder (line 1 the port, line 2 the path), or null while it is not there. */
export function readDevToolsPortFile(profileDir) {
  try {
    const [port, path] = readFileSync(join(profileDir, 'DevToolsActivePort'), 'utf8').split(/\r?\n/);
    return /^\d{2,5}$/.test(port ?? '') && /^\/devtools\/browser\/[\w-]+$/.test(path ?? '') ? `ws://127.0.0.1:${port}${path}` : null;
  } catch { return null; }
}

/**
 * Resolve profile and temp directories that the detected browser binary can actually read/write.
 * Ubuntu's Snap Chromium (`/snap/bin/chromium`) is blocked by AppArmor from hidden dot-folders under
 * `$HOME` (like `~/.strata/...`) and has a private `/tmp` namespace; placing its profile and temp
 * folders inside `~/snap/chromium/common/` lets both headless CDP and native Sign-In share cookies
 * cleanly without requiring Google Chrome.
 */
export function resolveBrowserStoragePaths(
  browserPath,
  configuredProfileDir,
  { platform = process.platform, homeDir = homedir(), tempDir = tmpdir() } = {},
) {
  const isSnapChromium = platform === 'linux'
    && typeof browserPath === 'string'
    && /(?:^|\/)snap\/bin\/chromium\b|\/snap\/chromium\//.test(browserPath);
  if (!isSnapChromium || !homeDir) {
    return { profileDir: configuredProfileDir, tempBaseDir: tempDir, isSnapChromium: false };
  }
  const snapCommon = join(homeDir, 'snap', 'chromium', 'common');
  if (!configuredProfileDir) {
    return { profileDir: null, tempBaseDir: snapCommon, isSnapChromium: true };
  }
  const absHome = resolve(homeDir);
  const absProfile = resolve(configuredProfileDir);
  const relToHome = absProfile.startsWith(absHome + sep) ? absProfile.slice(absHome.length + 1) : null;
  const blockedBySnap = !relToHome || relToHome.startsWith('.');
  return {
    profileDir: blockedBySnap ? join(snapCommon, 'polystrata-automation-profile') : absProfile,
    tempBaseDir: snapCommon,
    isSnapChromium: true,
  };
}

/** Delete stale `strata-vbrowser-*` folders in `tmpdir()` older than `maxAgeMs` (default 2 hours). */
export function sweepTempDirs({ baseDir = tmpdir(), maxAgeMs = TEMP_DIR_MAX_AGE_MS, now = Date.now } = {}) {
  let swept = 0;
  let entries = [];
  try { entries = readdirSync(baseDir, { withFileTypes: true }); } catch { return 0; }
  const cutoff = now() - maxAgeMs;
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith('strata-vbrowser-')) continue;
    const full = join(baseDir, entry.name);
    try {
      if (statSync(full).mtimeMs <= cutoff) {
        rmSync(full, { recursive: true, force: true });
        swept++;
      }
    } catch { /* in use or already gone */ }
  }
  return swept;
}

const SINGLETON_FILES = ['SingletonLock', 'SingletonSocket', 'SingletonCookie', 'DevToolsActivePort'];

function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 1) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err?.code === 'EPERM';
  }
}

function readLinuxCmdline(pid) {
  if (process.platform !== 'linux') return null;
  try {
    return readFileSync(`/proc/${pid}/cmdline`, 'utf8').split('\0').filter(Boolean);
  } catch {
    return null;
  }
}

function unlinkSingletonFiles(profileDir) {
  for (const name of SINGLETON_FILES) {
    try { rmSync(join(profileDir, name), { force: true }); } catch {}
  }
}

/**
 * Inspect a persistent Chromium profile directory before launching headless CDP.
 * Clears stale `SingletonLock` files (dead PID, mismatched host, or recycled PID),
 * reaps orphaned headless Chromium processes left behind by a prior host crash/restart,
 * and detects an active visible user browser without killing it.
 */
export async function preparePersistentProfile(profileDir, { reapOrphanHeadless = true } = {}) {
  mkdirSync(profileDir, { recursive: true });
  try { rmSync(join(profileDir, 'DevToolsActivePort'), { force: true }); } catch {}
  const lockPath = join(profileDir, 'SingletonLock');
  let target = null;
  try {
    const st = lstatSync(lockPath);
    if (st.isSymbolicLink()) target = readlinkSync(lockPath);
  } catch {
    // No SingletonLock: remove any orphaned socket/cookie leftovers.
    for (const name of ['SingletonSocket', 'SingletonCookie']) {
      try { rmSync(join(profileDir, name), { force: true }); } catch {}
    }
    return { status: 'clean' };
  }

  const m = typeof target === 'string' ? target.match(/^(.*)-(\d+)$/) : null;
  if (!m) {
    unlinkSingletonFiles(profileDir);
    return { status: 'cleared-stale' };
  }
  const lockHost = m[1];
  const pid = Number(m[2]);
  if ((lockHost && lockHost !== hostname()) || !isPidAlive(pid)) {
    unlinkSingletonFiles(profileDir);
    return { status: 'cleared-stale', pid };
  }

  const cmdline = readLinuxCmdline(pid);
  if (cmdline) {
    const usesProfile = cmdline.some(arg => arg.includes(profileDir));
    if (!usesProfile) {
      unlinkSingletonFiles(profileDir);
      return { status: 'cleared-stale', pid };
    }
    const isHeadless = cmdline.some(arg => arg.startsWith('--headless'));
    if (!isHeadless) {
      return { status: 'busy-visible', pid };
    }
    if (reapOrphanHeadless) {
      try { process.kill(pid, 'SIGTERM'); } catch {}
      const deadline = Date.now() + 1500;
      while (Date.now() < deadline && isPidAlive(pid)) await sleep(80);
      if (isPidAlive(pid)) {
        try { process.kill(pid, 'SIGKILL'); } catch {}
        const killDeadline = Date.now() + 500;
        while (Date.now() < killDeadline && isPidAlive(pid)) await sleep(50);
      }
      if (!isPidAlive(pid)) {
        unlinkSingletonFiles(profileDir);
        return { status: 'reaped-orphan', pid };
      }
    }
    return { status: 'busy-headless', pid };
  }
  return { status: 'busy-unknown', pid };
}
const BLOCKED_HOSTS = new Set([
  '169.254.169.254',
  '100.100.100.200',
  'metadata.google.internal',
  'metadata.internal',
  '[fd00:ec2::254]',
]);

const sleep = ms => new Promise(r => setTimeout(r, ms));

/** Minimal RFC-6455 loopback WebSocket fallback in case `globalThis.WebSocket` is absent on older Node builds. */
function connectWebSocket(wsUrl) {
  if (typeof globalThis.WebSocket === 'function') {
    return new Promise((resolvePromise, rejectPromise) => {
      const ws = new globalThis.WebSocket(wsUrl);
      const onOpen = () => {
        ws.removeEventListener('error', onErr);
        resolvePromise({
          send: text => ws.send(text),
          onMessage: fn => ws.addEventListener('message', e => fn(typeof e.data === 'string' ? e.data : Buffer.from(e.data).toString('utf8'))),
          onClose: fn => ws.addEventListener('close', fn),
          close: () => { try { ws.close(); } catch {} },
        });
      };
      const onErr = err => rejectPromise(err?.error ?? new Error(`WebSocket connection failed: ${wsUrl}`));
      ws.addEventListener('open', onOpen, { once: true });
      ws.addEventListener('error', onErr, { once: true });
    });
  }
  return new Promise((resolvePromise, rejectPromise) => {
    const parsed = new URL(wsUrl);
    const key = randomBytes(16).toString('base64');
    const req = httpRequest({
      hostname: parsed.hostname,
      port: Number(parsed.port),
      path: parsed.pathname + parsed.search,
      headers: {
        Connection: 'Upgrade',
        Upgrade: 'websocket',
        'Sec-WebSocket-Version': '13',
        'Sec-WebSocket-Key': key,
      },
    });
    req.on('error', rejectPromise);
    req.on('upgrade', (_res, socket) => {
      const listeners = [];
      const closeListeners = [];
      let buf = Buffer.alloc(0);
      let frag = [];
      socket.on('data', chunk => {
        buf = Buffer.concat([buf, chunk]);
        while (buf.length >= 2) {
          const b0 = buf[0], b1 = buf[1];
          const fin = (b0 & 0x80) !== 0;
          const opcode = b0 & 0x0f;
          const masked = (b1 & 0x80) !== 0;
          let len = b1 & 0x7f;
          let offset = 2;
          if (len === 126) {
            if (buf.length < 4) return;
            len = buf.readUInt16BE(2);
            offset = 4;
          } else if (len === 127) {
            if (buf.length < 10) return;
            len = Number(buf.readBigUInt64BE(2));
            offset = 10;
          }
          const maskLen = masked ? 4 : 0;
          if (buf.length < offset + maskLen + len) return;
          const payload = Buffer.from(buf.subarray(offset + maskLen, offset + maskLen + len));
          if (masked) {
            const mask = buf.subarray(offset, offset + 4);
            for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
          }
          buf = buf.subarray(offset + maskLen + len);
          if (opcode === 0x8) { socket.end(); return; }
          if (opcode === 0x9) {
            const pong = Buffer.alloc(2 + payload.length);
            pong[0] = 0x8a;
            pong[1] = payload.length;
            payload.copy(pong, 2);
            socket.write(pong);
            continue;
          }
          frag.push(payload);
          if (fin) {
            const full = Buffer.concat(frag).toString('utf8');
            frag = [];
            for (const fn of listeners) fn(full);
          }
        }
      });
      socket.on('close', () => closeListeners.forEach(fn => fn()));
      const send = text => {
        const data = Buffer.from(text, 'utf8');
        const mask = randomBytes(4);
        let head;
        if (data.length < 126) {
          head = Buffer.from([0x81, 0x80 | data.length]);
        } else if (data.length < 65536) {
          head = Buffer.alloc(4);
          head[0] = 0x81;
          head[1] = 0x80 | 126;
          head.writeUInt16BE(data.length, 2);
        } else {
          head = Buffer.alloc(10);
          head[0] = 0x81;
          head[1] = 0x80 | 127;
          head.writeBigUInt64BE(BigInt(data.length), 2);
        }
        const maskedData = Buffer.alloc(data.length);
        for (let i = 0; i < data.length; i++) maskedData[i] = data[i] ^ mask[i & 3];
        socket.write(Buffer.concat([head, mask, maskedData]));
      };
      resolvePromise({
        send,
        onMessage: fn => listeners.push(fn),
        onClose: fn => closeListeners.push(fn),
        close: () => { try { socket.destroy(); } catch {} },
      });
    });
    req.end();
  });
}

/** Validate that a target URL cannot SSRF internal PolyStrata ports, cloud metadata, or files outside the chat workspace. */
export function validateBrowserTarget(rawUrl, { hostPort, forbiddenPorts = [], workspacePath = null } = {}) {
  const input = String(rawUrl ?? '').trim();
  if (!input) throw new Error('Provide a URL or HTML file path to open.');

  if (workspacePath && !/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(input) && !input.startsWith('//')) {
    const root = realpathSync(workspacePath);
    const full = resolve(root, input);
    if (existsSync(full)) {
      const real = realpathSync(full);
      const inside = real === root || real.startsWith(root + sep);
      if (!inside) throw new Error('Browser access outside the current workspace folder is blocked.');
      return { url: pathToFileURL(real).href, displayUrl: input, localFile: real };
    }
  }

  let parsed;
  try {
    parsed = new URL(/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(input) ? input : `https://${input}`);
  } catch {
    throw new Error(`Invalid browser URL: ${input}`);
  }

  if (parsed.protocol === 'file:') {
    if (!workspacePath) throw new Error('Local file:// URLs require an active workspace folder.');
    const root = realpathSync(workspacePath);
    let targetPath;
    try { targetPath = realpathSync(new URL(parsed.href)); } catch { throw new Error('That local file does not exist.'); }
    if (targetPath !== root && !targetPath.startsWith(root + sep)) {
      throw new Error('Browser file:// access outside the chat workspace folder is blocked.');
    }
    return { url: parsed.href, displayUrl: targetPath.slice(root.length + 1).replace(/\\/g, '/') || parsed.pathname, localFile: targetPath };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported browser protocol "${parsed.protocol}" (use https://, http://, or a workspace HTML file).`);
  }

  const host = parsed.hostname.toLowerCase();
  if (BLOCKED_HOSTS.has(host) || /^169\.254\./.test(host)) {
    throw new Error('Access to cloud metadata addresses is blocked.');
  }

  const isLoopback = host === '127.0.0.1' || host === 'localhost' || host === '[::1]' || host === '::1';
  if (isLoopback) {
    const port = Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80));
    if (forbiddenPorts.includes(port)) {
      throw new Error('Access to internal PolyStrata engine or bridge ports is blocked.');
    }
    if (hostPort && port === Number(hostPort) && !parsed.pathname.startsWith('/api/visual-browser/stage/')) {
      throw new Error('Access to PolyStrata internal API routes from the visual browser is blocked.');
    }
  }

  return { url: parsed.href, displayUrl: parsed.href, localFile: null };
}

class CdpConnection {
  constructor(ws) {
    this.ws = ws;
    this.seq = 0;
    this.pending = new Map();
    this.events = new Map();
    this.closed = false;

    ws.onMessage(raw => {
      let msg;
      try { msg = JSON.parse(raw); } catch { return; }
      if (msg.id) {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        clearTimeout(entry.timer);
        this.pending.delete(msg.id);
        if (msg.error) entry.reject(new Error(msg.error.message || 'CDP command failed'));
        else entry.resolve(msg.result ?? {});
        return;
      }
      if (msg.method) {
        const list = this.events.get(msg.method);
        if (list) for (const fn of list) { try { fn(msg.params ?? {}); } catch {} }
      }
    });

    ws.onClose(() => {
      this.closed = true;
      for (const p of this.pending.values()) {
        clearTimeout(p.timer);
        p.reject(new Error('Browser connection closed.'));
      }
      this.pending.clear();
    });
  }

  send(method, params = {}, timeoutMs = 20_000) {
    if (this.closed) return Promise.reject(new Error('Browser connection closed.'));
    const id = ++this.seq;
    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectPromise(new Error(`Browser action timed out (${method}).`));
      }, timeoutMs);
      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, timer });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  call(method, params = {}, timeoutMs = 20_000) {
    return this.send(method, params, timeoutMs);
  }

  on(method, fn) {
    const list = this.events.get(method) ?? [];
    list.push(fn);
    this.events.set(method, list);
  }

  close() {
    this.closed = true;
    this.ws.close();
  }
}

function keySpec(key, code = '', keyCode = 0) {
  const map = {
    Enter: { key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' },
    Tab: { key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 },
    Escape: { key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 },
    Backspace: { key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8 },
    Delete: { key: 'Delete', code: 'Delete', windowsVirtualKeyCode: 46 },
    Home: { key: 'Home', code: 'Home', windowsVirtualKeyCode: 36 },
    End: { key: 'End', code: 'End', windowsVirtualKeyCode: 35 },
    ArrowDown: { key: 'ArrowDown', code: 'ArrowDown', windowsVirtualKeyCode: 40 },
    ArrowUp: { key: 'ArrowUp', code: 'ArrowUp', windowsVirtualKeyCode: 38 },
    ArrowLeft: { key: 'ArrowLeft', code: 'ArrowLeft', windowsVirtualKeyCode: 37 },
    ArrowRight: { key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39 },
    PageDown: { key: 'PageDown', code: 'PageDown', windowsVirtualKeyCode: 34 },
    PageUp: { key: 'PageUp', code: 'PageUp', windowsVirtualKeyCode: 33 },
    Space: { key: ' ', code: 'Space', windowsVirtualKeyCode: 32, text: ' ' },
    ' ': { key: ' ', code: 'Space', windowsVirtualKeyCode: 32, text: ' ' },
  };
  const k = String(key ?? '');
  if (map[k]) return map[k];
  const vk = Number.isInteger(keyCode) && keyCode > 0 ? keyCode : (k.length === 1 ? k.toUpperCase().charCodeAt(0) : 0);
  const resolvedCode = code ? String(code) : (k.length === 1 && /[a-z]/i.test(k) ? `Key${k.toUpperCase()}` : k);
  return {
    key: k,
    code: resolvedCode,
    windowsVirtualKeyCode: vk,
    ...(k.length === 1 ? { text: k } : {}),
  };
}

function editingCommandsForKey(key, modifiers) {
  const hasAccel = (modifiers & (2 | 4)) !== 0; // Ctrl or Meta
  if (!hasAccel) return null;
  const k = String(key ?? '').toLowerCase();
  const shift = (modifiers & 8) !== 0;
  if (k === 'a') return ['selectAll'];
  if (k === 'c') return ['copy'];
  if (k === 'x') return ['cut'];
  if (k === 'z') return [shift ? 'redo' : 'undo'];
  if (k === 'y') return ['redo'];
  return null;
}

export function createVisualBrowserManager({
  hostPort = () => 8787,
  forbiddenPorts = () => [],
  publish = () => {},
  publishFrame = null,
  findBrowserImpl = findBrowser,
  spawnImpl = spawn,
  searcher = createDuckDuckGoSearch(),
  animationDelayMs = 560,
  maxSessions = MAX_SESSIONS,
  screencastIdleMs = SCREENCAST_IDLE_MS,
  sweepOnInit = true,
  automationProfileDir = null,
} = {}) {
  const persistentProfileDir = automationProfileDir ? resolve(String(automationProfileDir)) : null;
  const storageForBrowser = (browserPath = null) => resolveBrowserStoragePaths(browserPath, persistentProfileDir);
  const makeTempProfileDir = (browserPath = null) => {
    const base = storageForBrowser(browserPath).tempBaseDir;
    mkdirSync(base, { recursive: true });
    return mkdtempSync(join(base, 'strata-vbrowser-'));
  };
  if (sweepOnInit) {
    try { sweepTempDirs(); } catch { /* best effort */ }
    try {
      const snapBase = storageForBrowser(findBrowserImpl()?.path).tempBaseDir;
      if (snapBase !== tmpdir()) sweepTempDirs({ baseDir: snapBase });
    } catch { /* best effort */ }
  }
  /** @type {Map<string, any>} */
  const sessions = new Map();
  /** @type {Map<string, { sessionId: string, html: string, title: string }>} */
  const stagePages = new Map();
  /** @type {{ sessionId: string, proc: any, returnUrl: string | null, browserName: string, startedAt: number, reconnecting: boolean } | null} */
  let nativeSignIn = null;
  let lifecycleChain = Promise.resolve();
  function runLifecycle(fn) {
    const p = lifecycleChain.then(fn, fn);
    lifecycleChain = p.then(() => {}, () => {});
    return p;
  }

  function nativeSignInView(sessionId = null) {
    if (!nativeSignIn) return null;
    const sid = sessionId ? String(sessionId) : nativeSignIn.sessionId;
    return {
      sessionId: sid,
      active: true,
      status: 'native-signin',
      url: nativeSignIn.returnUrl || 'about:blank',
      displayUrl: nativeSignIn.returnUrl || '',
      title: nativeSignIn.browserName || 'Chrome',
      isLocalStage: false,
      isStartPage: false,
      persistent: true,
      nativeSignIn: {
        active: true,
        browserName: nativeSignIn.browserName,
        returnUrl: nativeSignIn.returnUrl,
        startedAt: nativeSignIn.startedAt,
      },
      stageHtml: null,
      viewport: { ...VIEWPORT_PRESETS.desktop },
      cursor: { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
      highlight: null,
      tabs: [],
      activeTabId: null,
      steps: [],
      consoleErrors: [],
      updatedAt: Date.now(),
      frame: null,
    };
  }

  function publicTabs(sess) {
    return (sess.tabs ?? []).map(t => ({
      id: t.targetId,
      title: t.title || (t.url && t.url !== 'about:blank' ? t.url : 'New tab'),
      url: t.url || '',
    }));
  }

  function publicView(sess, includeFrame = true) {
    return {
      sessionId: sess.sessionId,
      active: sess.active,
      status: sess.status,
      url: sess.url,
      displayUrl: sess.displayUrl,
      title: sess.title,
      isLocalStage: sess.isLocalStage,
      isStartPage: Boolean(sess.isStartPage),
      persistent: Boolean(sess.persistentProfile),
      nativeSignIn: null,
      stageHtml: sess.isLocalStage ? sess.stageHtml : null,
      viewport: sess.viewport,
      cursor: sess.cursor,
      highlight: sess.highlight,
      tabs: publicTabs(sess),
      activeTabId: sess.activeTargetId ?? null,
      steps: sess.steps.slice(-12),
      consoleErrors: sess.consoleErrors.slice(-6),
      updatedAt: sess.updatedAt,
      ...(includeFrame && sess.frame ? { frame: sess.frame } : {}),
    };
  }

  function emit(sess, includeFrame = true) {
    sess.updatedAt = Date.now();
    if (includeFrame && sess.frame) sess.firstFrameEmitted = true;
    publish(publicView(sess, includeFrame));
  }

  function flushLiveFrame(sess) {
    if (sess.frameFlushTimer) {
      clearTimeout(sess.frameFlushTimer);
      sess.frameFlushTimer = null;
    }
    if (!sess.active || !sess.frame) return;
    sess.lastFrameEmitAt = Date.now();
    if (publishFrame && sess.firstFrameEmitted) {
      publishFrame({ sessionId: sess.sessionId, frame: sess.frame, seq: sess.frameSeq });
    } else {
      emit(sess, true);
    }
  }

  function scheduleLiveFrame(sess) {
    const now = Date.now();
    const elapsed = now - (sess.lastFrameEmitAt ?? 0);
    if (!sess.firstFrameEmitted || elapsed >= FRAME_EMIT_MIN_INTERVAL_MS) {
      flushLiveFrame(sess);
      return;
    }
    if (!sess.frameFlushTimer) {
      sess.frameFlushTimer = setTimeout(() => flushLiveFrame(sess), Math.max(4, FRAME_EMIT_MIN_INTERVAL_MS - elapsed));
      sess.frameFlushTimer.unref?.();
    }
  }

  function cancelFallbackCapture(sess) {
    if (sess.fallbackCaptureTimer) {
      clearTimeout(sess.fallbackCaptureTimer);
      sess.fallbackCaptureTimer = null;
    }
  }

  function scheduleFallbackCapture(sess, delayMs = 200) {
    cancelFallbackCapture(sess);
    const seqAtSchedule = sess.frameSeq ?? 0;
    sess.fallbackCaptureTimer = setTimeout(() => {
      sess.fallbackCaptureTimer = null;
      if (!sess.active || !sess.cdp || sess.cdp.closed) return;
      if ((sess.frameSeq ?? 0) !== seqAtSchedule) return;
      void captureFrame(sess).then(f => {
        if (f && sess.active) flushLiveFrame(sess);
      });
    }, delayMs);
    sess.fallbackCaptureTimer.unref?.();
  }

  function touchIdle(sess) {
    if (sess.idleTimer) clearTimeout(sess.idleTimer);
    const ttl = sess.persistentProfile ? PERSISTENT_IDLE_TTL_MS : IDLE_TTL_MS;
    sess.idleTimer = setTimeout(() => { void closeSession(sess.sessionId); }, ttl);
    sess.idleTimer.unref?.();
  }

  function armScreencastIdle(sess) {
    if (sess.screencastTimer) clearTimeout(sess.screencastTimer);
    if (!(screencastIdleMs > 0)) return;
    sess.screencastTimer = setTimeout(() => {
      sess.screencastTimer = null;
      if (!sess.active || !sess.cdp || sess.cdp.closed || !sess.screencastActive) return;
      sess.screencastActive = false;
      sess.cdp.send('Page.stopScreencast', {}, 2000).catch(() => {});
    }, screencastIdleMs);
    sess.screencastTimer.unref?.();
  }

  async function ensureScreencast(sess, restart = false) {
    if (!sess.cdp || sess.cdp.closed) return;
    if (restart && sess.screencastActive) {
      sess.screencastActive = false;
      await sess.cdp.send('Page.stopScreencast', {}, 1500).catch(() => {});
    }
    if (!sess.screencastActive) {
      sess.screencastActive = true;
      await sess.cdp.send('Page.startScreencast', {
        format: 'jpeg',
        quality: 68,
        maxWidth: Math.max(320, sess.viewport?.width || 1280),
        maxHeight: Math.max(320, sess.viewport?.height || 800),
        everyNthFrame: 1,
      }, 4000).catch(() => { sess.screencastActive = false; });
    }
    armScreencastIdle(sess);
  }

  function upsertTab(sess, info) {
    if (!info || info.type !== 'page' || !info.targetId) return null;
    const url = String(info.url ?? '');
    const title = String(info.title ?? '');
    let tab = sess.tabs.find(t => t.targetId === info.targetId);
    if (!tab) {
      tab = {
        targetId: info.targetId,
        url,
        title,
        openerId: info.openerId || null,
      };
      sess.tabs.push(tab);
      return { tab, created: true };
    }
    if (url) tab.url = url;
    if (title) tab.title = title;
    if (info.openerId && !tab.openerId) tab.openerId = info.openerId;
    return { tab, created: false };
  }

  async function syncTargetsFromHttp(sess) {
    if (!sess.cdpOrigin) return [];
    try {
      const res = await fetch(`${sess.cdpOrigin}/json/list`, { signal: AbortSignal.timeout(2500) });
      if (!res.ok) return [];
      const list = await res.json();
      return Array.isArray(list) ? list.filter(t => t.type === 'page' && t.id) : [];
    } catch {
      return [];
    }
  }

  async function attachPageTarget(sess, targetId, { isPopup = false } = {}) {
    const seq = ++sess.switchSeq;
    const prevCdp = sess.cdp;
    const prevWasActive = prevCdp && !prevCdp.closed;
    if (prevWasActive) {
      prevCdp.send('Page.stopScreencast', {}, 800).catch(() => {});
    }

    const pageWsUrl = `${sess.cdpWsOrigin}/devtools/page/${targetId}`;
    const ws = await connectWebSocket(pageWsUrl);
    if (seq !== sess.switchSeq || !sess.active) {
      try { ws.close(); } catch {}
      return;
    }
    const cdp = new CdpConnection(ws);
    sess.screencastActive = false;
    cancelFallbackCapture(sess);
    if (sess.frameFlushTimer) {
      clearTimeout(sess.frameFlushTimer);
      sess.frameFlushTimer = null;
    }
    sess.cdp = cdp;
    sess.activeTargetId = targetId;

    // Drain any in-flight CDP response (e.g. the mouseReleased that triggered window.open) before closing prevCdp.
    if (prevWasActive && prevCdp !== cdp) {
      const closePrev = () => { try { prevCdp.close(); } catch {} };
      if (prevCdp.pending.size === 0) closePrev();
      else setTimeout(closePrev, 250).unref?.();
    }

    const tab = sess.tabs.find(t => t.targetId === targetId);
    const isStartUrl = u => typeof u === 'string' && u.startsWith('data:text/html');
    if (isPopup) {
      sess.isLocalStage = false;
      sess.isStartPage = isStartUrl(tab?.url);
      sess.stageHtml = null;
      sess.highlight = null;
      sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
      if (sess.isStartPage) {
        sess.url = 'about:blank';
        sess.displayUrl = '';
        sess.title = 'Automation Browser';
      } else if (tab?.url && tab.url !== 'about:blank' && !tab.url.includes('/api/visual-browser/stage/')) {
        sess.url = tab.url;
        sess.displayUrl = tab.url;
      }
      if (!sess.isStartPage && tab?.title) sess.title = tab.title;
      addStep(sess, 'open', 'Opened new window', tab?.title || tab?.url || '');
    } else if (tab) {
      const isStart = isStartUrl(tab.url);
      const staged = tab.url.includes('/api/visual-browser/stage/') && !isStart;
      sess.isLocalStage = staged && Boolean(sess.stageHtml);
      sess.isStartPage = isStart;
      if (isStart) {
        sess.url = 'about:blank';
        sess.displayUrl = '';
        sess.title = 'Automation Browser';
      } else if (!staged && tab.url && tab.url !== 'about:blank') {
        sess.url = tab.url;
        sess.displayUrl = tab.url;
      }
      if (!isStart && tab.title) sess.title = tab.title;
    }

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('DOM.enable');
    await cdp.send('Page.bringToFront').catch(() => {});
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: sess.viewport.width,
      height: sess.viewport.height,
      deviceScaleFactor: 1,
      mobile: sess.viewport.preset !== 'desktop',
    });

    cdp.on('Runtime.consoleAPICalled', params => {
      if (sess.cdp !== cdp) return;
      if (params.type === 'error') {
        const text = (params.args ?? []).map(a => a.value ?? a.description ?? '').filter(Boolean).join(' ').slice(0, 220);
        if (text) {
          sess.consoleErrors.push(text);
          if (sess.consoleErrors.length > 20) sess.consoleErrors.shift();
        }
      }
    });
    cdp.on('Runtime.exceptionThrown', params => {
      if (sess.cdp !== cdp) return;
      const desc = params.exceptionDetails?.exception?.description || params.exceptionDetails?.text || '';
      if (desc) {
        sess.consoleErrors.push(String(desc).split('\n')[0].slice(0, 220));
        if (sess.consoleErrors.length > 20) sess.consoleErrors.shift();
      }
    });
    cdp.on('Page.screencastFrame', params => {
      if (params.sessionId !== undefined) {
        cdp.send('Page.screencastFrameAck', { sessionId: params.sessionId }).catch(() => {});
      }
      if (sess.cdp !== cdp || !params.data) return;
      sess.frame = `data:image/jpeg;base64,${params.data}`;
      sess.frameSeq = (sess.frameSeq ?? 0) + 1;
      cancelFallbackCapture(sess);
      scheduleLiveFrame(sess);
    });
    cdp.on('Page.frameNavigated', params => {
      if (sess.cdp !== cdp) return;
      const frame = params?.frame;
      if (!frame || frame.parentId || !frame.url) return;
      const curTab = sess.tabs.find(t => t.targetId === targetId);
      if (curTab) curTab.url = frame.url;
      if (sess.isLocalStage) return;
      if (frame.url.startsWith('data:text/html')) {
        sess.isStartPage = true;
        sess.url = 'about:blank';
        sess.displayUrl = '';
        sess.title = 'Automation Browser';
        emit(sess, false);
        return;
      }
      if (frame.url === 'about:blank' || frame.url.includes('/api/visual-browser/stage/')) return;
      sess.isStartPage = false;
      if (sess.url !== frame.url) {
        sess.url = frame.url;
        sess.displayUrl = frame.url;
        emit(sess, false);
      }
    });
    cdp.on('Page.loadEventFired', () => {
      if (sess.cdp !== cdp || !sess.active || cdp.closed) return;
      void (async () => {
        try {
          const meta = await evaluate(sess, '({ url: location.href, title: document.title })');
          const curTab = sess.tabs.find(t => t.targetId === targetId);
          if (meta?.url) {
            if (curTab) curTab.url = meta.url;
            if (meta.url.startsWith('data:text/html')) {
              sess.isStartPage = true;
              sess.url = 'about:blank';
              sess.displayUrl = '';
            } else if (!sess.isLocalStage && !meta.url.includes('/api/visual-browser/stage/')) {
              sess.isStartPage = false;
              sess.url = meta.url;
              sess.displayUrl = meta.url;
            }
          }
          if (meta?.title) {
            if (curTab) curTab.title = meta.title;
            if (!sess.isLocalStage) sess.title = meta.title;
          }
          emit(sess, false);
          scheduleFallbackCapture(sess, 120);
        } catch { /* ignore transient navigation errors */ }
      })();
    });
    cdp.on('Page.windowOpen', () => {
      if (sess.cdp !== cdp || !sess.active) return;
      // Fallback check in case a popup target was created without Target.targetCreated firing first
      const seenBefore = new Set(sess.tabs.map(t => t.targetId));
      setTimeout(() => {
        if (!sess.active || sess.cdp !== cdp) return;
        void syncTargetsFromHttp(sess).then(list => {
          const newest = list.find(t => !seenBefore.has(t.id));
          if (newest && !sess.tabs.some(t => t.targetId === newest.id)) {
            upsertTab(sess, { targetId: newest.id, type: 'page', url: newest.url, title: newest.title, openerId: targetId });
            queueSwitchTarget(sess, newest.id, { isPopup: true });
          }
        });
      }, 260).unref?.();
    });

    await ensureScreencast(sess);
    if (isPopup || sess.initialTargetReady) {
      try {
        const meta = await evaluate(sess, '({ url: location.href, title: document.title })');
        const curTab = sess.tabs.find(t => t.targetId === targetId);
        if (meta?.url && !meta.url.includes('/api/visual-browser/stage/') && meta.url !== 'about:blank') {
          if (curTab) curTab.url = meta.url;
          sess.url = meta.url;
          sess.displayUrl = meta.url;
        }
        if (meta?.title) {
          if (curTab) curTab.title = meta.title;
          sess.title = meta.title;
        }
      } catch { /* popup may still be navigating */ }
      emit(sess, false);
      scheduleFallbackCapture(sess, 140);
    }
  }

  function queueSwitchTarget(sess, targetId, opts = {}) {
    const p = (sess.switchChain ?? Promise.resolve()).then(async () => {
      if (!sess.active) return;
      if (sess.activeTargetId === targetId && sess.cdp && !sess.cdp.closed) return;
      if (!sess.tabs.some(t => t.targetId === targetId)) return;
      await attachPageTarget(sess, targetId, opts);
    });
    sess.switchChain = p.catch(() => {});
    return p;
  }

  function addStep(sess, kind, label, detail = '') {
    sess.steps.push({ id: randomUUID().slice(0, 8), at: Date.now(), kind, label, ...(detail ? { detail } : {}) });
    if (sess.steps.length > 24) sess.steps.shift();
  }

  async function launchChromiumProcess(found, sess, profileDir, isPersistent) {
    sess.profileDir = profileDir;
    sess.persistentProfile = isPersistent;
    const args = [
      '--headless=new',
      '--remote-debugging-port=0',
      '--remote-allow-origins=*',
      `--user-data-dir=${profileDir}`,
      ...(isPersistent && process.platform === 'linux' ? ['--password-store=basic'] : []),
      `--window-size=${sess.viewport.width},${sess.viewport.height}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-networking',
      '--disable-background-timer-throttling',
      '--disable-backgrounding-occluded-windows',
      '--disable-renderer-backgrounding',
      '--disable-ipc-flooding-protection',
      '--disable-sync',
      '--disable-extensions',
      '--disable-default-apps',
      '--disable-popup-blocking',
      '--mute-audio',
      '--hide-scrollbars',
      '--disable-gpu-sandbox',
      'about:blank',
    ];
    const proc = spawnImpl(found.path, args, { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    sess.proc = proc;
    sess.browserLog = '';                                  // the end of what the browser printed: said with a navigation that timed out
    proc.stderr?.on('data', chunk => { sess.browserLog = (sess.browserLog + chunk.toString('utf8')).slice(-2000); });

    try {
      return await new Promise((resolvePromise, rejectPromise) => {
        let stderr = '', settled = false;
        const finish = (fn, value) => { if (settled) return; settled = true; clearTimeout(timer); clearInterval(poll); proc.stderr?.off('data', onData); fn(value); };
        const timer = setTimeout(() => finish(rejectPromise, new Error(`${found.name} did not open its DevTools port in time.`)), 15_000);
        const onData = chunk => {
          stderr += chunk.toString('utf8');
          const m = stderr.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/[^\r\n]+)/i);
          if (m) finish(resolvePromise, m[1].trim());
        };
        /* A browser with a pending update (Chrome or Edge that was updated while it kept running) hands the start over to a new process and the first one
         * exits with code 0, so its stderr never says "DevTools listening". The browser always writes DevToolsActivePort into its profile folder: read that too. */
        const poll = setInterval(() => { const url = readDevToolsPortFile(profileDir); if (url) finish(resolvePromise, url); }, 100);
        proc.stderr?.on('data', onData);
        proc.once('error', err => finish(rejectPromise, err));
        proc.once('exit', code => {
          if (code === 0) return;                          /* a hand-over, not a failure: the port file or the timeout decides */
          const tail = stderr.trim().split(/\r?\n/).filter(Boolean).slice(-1)[0] ?? '';
          const err = new Error(tail ? `${found.name} exited early (code ${code}): ${tail}` : `${found.name} exited early (code ${code}).`);
          err.exitCode = code;
          finish(rejectPromise, err);
        });
      });
    } catch (err) {
      if (proc.exitCode === null) {
        try { proc.kill('SIGKILL'); } catch {}
      }
      if (sess.proc === proc) sess.proc = null;
      throw err;
    }
  }

  async function spawnCdpSession(sess) {
    const found = findBrowserImpl();
    if (!found.found || !found.path) {
      throw new Error('No Chrome, Microsoft Edge, or Chromium browser was found on this computer.');
    }

    const { profileDir: activePersistentDir } = storageForBrowser(found.path);
    let browserWsUrl;
    if (activePersistentDir) {
      const prep = await preparePersistentProfile(activePersistentDir);
      if (prep.status === 'busy-visible') {
        const tempDir = makeTempProfileDir(found.path);
        browserWsUrl = await launchChromiumProcess(found, sess, tempDir, false);
      } else {
        try {
          browserWsUrl = await launchChromiumProcess(found, sess, activePersistentDir, true);
        } catch (err) {
          if (err?.exitCode !== 21) throw err;
          // Exit code 21 (RESULT_CODE_PROFILE_IN_USE): clean up any stale lock or orphaned headless
          // Chromium once; if the persistent profile is still held by another browser, fall back cleanly
          // to a fresh temporary profile so browsing never fails with code 21.
          await sleep(250);
          const retryPrep = await preparePersistentProfile(activePersistentDir);
          if (retryPrep.status === 'cleared-stale' || retryPrep.status === 'reaped-orphan' || retryPrep.status === 'clean') {
            try {
              browserWsUrl = await launchChromiumProcess(found, sess, activePersistentDir, true);
            } catch (retryErr) {
              if (retryErr?.exitCode !== 21) throw retryErr;
              const tempDir = makeTempProfileDir(found.path);
              browserWsUrl = await launchChromiumProcess(found, sess, tempDir, false);
            }
          } else {
            const tempDir = makeTempProfileDir(found.path);
            browserWsUrl = await launchChromiumProcess(found, sess, tempDir, false);
          }
        }
      }
    } else {
      const tempDir = makeTempProfileDir(found.path);
      browserWsUrl = await launchChromiumProcess(found, sess, tempDir, false);
    }

    const parsedBrowserWs = new URL(browserWsUrl);
    sess.cdpWsOrigin = `${parsedBrowserWs.protocol}//${parsedBrowserWs.host}`;
    sess.cdpOrigin = `http://${parsedBrowserWs.host}`;

    let initialTargetId = null;
    for (let attempt = 0; attempt < 20; attempt++) {
      const pages = await syncTargetsFromHttp(sess);
      const page = pages.find(t => t.id && t.webSocketDebuggerUrl);
      if (page) {
        initialTargetId = page.id;
        upsertTab(sess, { targetId: page.id, type: 'page', url: page.url, title: page.title });
        break;
      }
      await sleep(120);
    }
    if (!initialTargetId) {
      const res = await fetch(`${sess.cdpOrigin}/json/new?about:blank`, { method: 'PUT', signal: AbortSignal.timeout(3000) });
      const created = await res.json();
      initialTargetId = created.id;
      upsertTab(sess, { targetId: created.id, type: 'page', url: created.url, title: created.title });
    }

    // Browser-level CDP connection tracks popup windows and new tabs (e.g. window.open / target="_blank").
    const browserWs = await connectWebSocket(browserWsUrl);
    const browserCdp = new CdpConnection(browserWs);
    sess.browserCdp = browserCdp;
    browserCdp.on('Target.targetCreated', params => {
      if (!sess.active) return;
      const info = params?.targetInfo;
      if (!info || info.type !== 'page' || !info.targetId) return;
      const res = upsertTab(sess, info);
      if (res?.created && sess.initialTargetReady) {
        void queueSwitchTarget(sess, info.targetId, { isPopup: true });
      }
    });
    browserCdp.on('Target.targetInfoChanged', params => {
      if (!sess.active) return;
      const info = params?.targetInfo;
      if (!info || info.type !== 'page' || !info.targetId) return;
      upsertTab(sess, info);
      if (info.targetId === sess.activeTargetId && !sess.isLocalStage) {
        let changed = false;
        if (info.url && info.url !== 'about:blank' && !info.url.startsWith('data:text/html') && !info.url.includes('/api/visual-browser/stage/') && sess.url !== info.url) {
          sess.isStartPage = false;
          sess.url = info.url;
          sess.displayUrl = info.url;
          changed = true;
        }
        if (info.title && sess.title !== info.title) {
          sess.title = info.title;
          changed = true;
        }
        if (changed) emit(sess, false);
      } else if (sess.tabs.length > 1) {
        emit(sess, false);
      }
    });
    browserCdp.on('Target.targetDestroyed', params => {
      if (!sess.active) return;
      const destroyedId = params?.targetId;
      if (!destroyedId) return;
      const idx = sess.tabs.findIndex(t => t.targetId === destroyedId);
      if (idx < 0) return;
      const [removed] = sess.tabs.splice(idx, 1);
      if (sess.activeTargetId === destroyedId) {
        const fallback = (removed?.openerId && sess.tabs.find(t => t.targetId === removed.openerId))
          ?? sess.tabs[Math.max(0, idx - 1)]
          ?? sess.tabs[0]
          ?? null;
        if (fallback) {
          void queueSwitchTarget(sess, fallback.targetId, { isPopup: false });
        }
      } else {
        emit(sess, false);
      }
    });
    await browserCdp.send('Target.setDiscoverTargets', { discover: true }).catch(() => {});

    await attachPageTarget(sess, initialTargetId, { isPopup: false });
    sess.initialTargetReady = true;
  }

  function adoptPersistentSession(targetSessionId) {
    if (!persistentProfileDir) return null;
    const existing = [...sessions.values()].find(s => s.persistentProfile);
    if (!existing) return null;
    if (existing.sessionId !== targetSessionId) {
      sessions.delete(existing.sessionId);
      existing.sessionId = targetSessionId;
      sessions.set(targetSessionId, existing);
      const staged = stagePages.get(existing.stageToken);
      if (staged) staged.sessionId = targetSessionId;
      const startStaged = stagePages.get(existing.startPageToken);
      if (startStaged) startStaged.sessionId = targetSessionId;
    }
    return existing;
  }

  async function ensureSession(sessionId) {
    return runLifecycle(async () => {
      if (nativeSignIn) {
        throw new Error(`A native ${nativeSignIn.browserName || 'Chrome'} window is currently open for sign-in. Close that window when done so the Automation Browser can reconnect with your saved session.`);
      }
      const id = String(sessionId || 'default');
      let sess = sessions.get(id) ?? adoptPersistentSession(id);
      if (!sess) {
        while (sessions.size >= maxSessions) {
          const oldest = [...sessions.values()].sort((a, b) => a.updatedAt - b.updatedAt)[0];
          if (!oldest) break;
          await closeSession(oldest.sessionId);
        }
        const stageToken = randomBytes(16).toString('hex');
        const startPageToken = randomBytes(16).toString('hex');
        sess = {
          sessionId: id,
          stageToken,
          startPageToken,
          active: true,
          status: 'browsing',
          url: 'about:blank',
          displayUrl: '',
          title: persistentProfileDir ? 'Automation Browser' : 'Live Browser',
          isLocalStage: false,
          isStartPage: false,
          persistentProfile: Boolean(persistentProfileDir),
          stageHtml: null,
          viewport: { ...VIEWPORT_PRESETS.desktop },
          cursor: { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
          highlight: null,
          frame: null,
          frameSeq: 0,
          firstFrameEmitted: false,
          frameFlushTimer: null,
          fallbackCaptureTimer: null,
          tabs: [],
          activeTargetId: null,
          cdpOrigin: null,
          cdpWsOrigin: null,
          browserCdp: null,
          initialTargetReady: false,
          switchSeq: 0,
          switchChain: Promise.resolve(),
          steps: [],
          consoleErrors: [],
          updatedAt: Date.now(),
          lastFrameEmitAt: 0,
          cdp: null,
          proc: null,
          profileDir: null,
          idleTimer: null,
          screencastTimer: null,
          screencastActive: false,
          inputChain: Promise.resolve(),
          starting: null,
        };
        sessions.set(id, sess);
      }
      sess.active = true;
      touchIdle(sess);
      if (!sess.cdp || sess.cdp.closed) {
        if (!sess.starting) {
          sess.starting = spawnCdpSession(sess).finally(() => { sess.starting = null; });
        }
        try {
          await sess.starting;
        } catch (err) {
          if (!sess.cdp || sess.cdp.closed) {
            sess.active = false;
            if (sessions.get(sess.sessionId) === sess) sessions.delete(sess.sessionId);
          }
          throw err;
        }
      } else {
        await sess.switchChain;
        await ensureScreencast(sess);
      }
      return sess;
    });
  }

  async function captureFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return null;
    try {
      const shot = await sess.cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 78 }, 8000);
      if (shot?.data) {
        sess.frame = `data:image/jpeg;base64,${shot.data}`;
        sess.lastFrameEmitAt = Date.now();
        return sess.frame;
      }
    } catch { /* ignore transient navigation frame miss */ }
    return sess.frame;
  }

  async function captureLlmFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return sess.frame;
    try {
      const vw = Math.max(320, sess.viewport?.width || 1280);
      const vh = Math.max(320, sess.viewport?.height || 800);
      const scale = vw > 800 ? Math.round((800 / vw) * 100) / 100 : 1;
      const shot = await sess.cdp.send('Page.captureScreenshot', {
        format: 'jpeg',
        quality: 62,
        clip: { x: 0, y: 0, width: vw, height: vh, scale },
      }, 6000);
      if (shot?.data) return `data:image/jpeg;base64,${shot.data}`;
    } catch { /* fall back to standard frame */ }
    return sess.frame;
  }

  async function evaluate(sess, expression) {
    const res = await sess.cdp.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (res?.exceptionDetails) {
      throw new Error(res.exceptionDetails.text || 'Script evaluation error in browser.');
    }
    return res?.result?.value;
  }

  async function takeSnapshot(sess) {
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    if (snap) {
      sess.title = snap.title || sess.title;
      if (!sess.isLocalStage) {
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
    }
    await captureFrame(sess);
    emit(sess, true);
    return snap;
  }

  async function navigate(sess, url) {
    const first = !sess.navigated;
    try {
      await sess.cdp.send('Page.navigate', { url }, first ? FIRST_NAVIGATE_TIMEOUT_MS : 20_000);
      sess.navigated = true;
    } catch (err) {
      const said = String(sess.browserLog || '').split(/\r?\n/).map(x => x.trim()).filter(x => x && !/DevTools listening/i.test(x)).slice(-4).join(' | ').slice(-400);
      if (said && /timed out/i.test(String(err?.message))) err.message += ` The browser said: ${said}`;
      throw err;
    }
  }

  async function waitForLoad(sess, timeoutMs = 8000) {
    const start = Date.now();
    await sleep(180);
    while (Date.now() - start < timeoutMs) {
      try {
        const state = await evaluate(sess, 'document.readyState');
        if (state === 'complete' || state === 'interactive') break;
      } catch { /* navigation in flight */ }
      await sleep(140);
    }
    await sleep(220);
  }

  async function resolveTarget(sess, { ref, x, y }) {
    if (ref) {
      const info = await evaluate(sess, resolveRefExpression(ref));
      if (!info) throw new Error(`Element @${String(ref).replace(/^@/, '')} is no longer on the page. Call browser_snapshot to refresh refs.`);
      return info;
    }
    if (typeof x === 'number' && typeof y === 'number') {
      return {
        ref: null,
        tag: 'point',
        type: '',
        label: `(${Math.round(x)}, ${Math.round(y)})`,
        rect: { x: Math.round(x - 14), y: Math.round(y - 14), width: 28, height: 28 },
        center: { x: Math.round(x), y: Math.round(y) },
      };
    }
    throw new Error('Provide either an element `ref` (e.g. "e2") from browser_snapshot or `x` and `y` coordinates.');
  }

  async function glideCursor(sess, target, actionLabel, tone = 'inspect') {
    const cx = Math.max(4, Math.min(sess.viewport.width - 4, target.center.x));
    const cy = Math.max(4, Math.min(sess.viewport.height - 4, target.center.y));
    const dist = sess.cursor.visible ? Math.hypot(cx - sess.cursor.x, cy - sess.cursor.y) : 0;
    if (!sess.cursor.visible || dist < 56) {
      const startX = Math.max(24, Math.min(sess.viewport.width - 24, cx > sess.viewport.width * 0.5 ? cx - 140 : cx + 140));
      const startY = Math.max(24, Math.min(sess.viewport.height - 24, cy > sess.viewport.height * 0.35 ? cy - 95 : cy + 95));
      sess.cursor = { ...sess.cursor, x: startX, y: startY, visible: true, label: null, clicking: false };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 130));
    }
    sess.cursor = {
      ...sess.cursor,
      x: cx,
      y: cy,
      visible: true,
      label: actionLabel,
      clicking: false,
    };
    sess.highlight = target.rect ? { ...target.rect, label: actionLabel, tone } : null;
    emit(sess, false);
    await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: cx, y: cy, button: 'none' }).catch(() => {});
    if (animationDelayMs > 0) await sleep(animationDelayMs);
    return { cx, cy };
  }

  function stageUrlFor(sess, title = 'Design Preview') {
    const port = Number(typeof hostPort === 'function' ? hostPort() : hostPort);
    return `http://127.0.0.1:${port}/api/visual-browser/stage/${sess.stageToken}?t=${Date.now()}#${encodeURIComponent(title)}`;
  }

  async function scanLoadedPage(sess, snap, label = 'Reading page') {
    const vw = sess.viewport.width || 1280;
    const vh = sess.viewport.height || 800;
    await captureFrame(sess);
    sess.cursor = {
      ...sess.cursor,
      x: Math.round(vw * 0.16),
      y: Math.round(vh * 0.14),
      visible: true,
      label,
      clicking: false,
    };
    emit(sess, true);
    if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 140));

    const visibleEls = Array.isArray(snap?.elements)
      ? snap.elements.filter(e => e.inViewport && e.rect?.width > 8 && e.rect?.height > 8)
      : [];
    const waypoints = [];
    waypoints.push({ x: Math.round(vw * 0.42), y: Math.round(vh * 0.25), label });
    const secondary = visibleEls.length >= 2 ? visibleEls[1] : null;
    if (secondary?.rect) {
      waypoints.push({
        x: Math.round(secondary.rect.x + Math.min(secondary.rect.width, 160) / 2),
        y: Math.round(secondary.rect.y + Math.min(secondary.rect.height, 44) / 2),
        label,
      });
    }
    for (const wp of waypoints) {
      sess.cursor = {
        ...sess.cursor,
        x: Math.max(16, Math.min(vw - 16, wp.x)),
        y: Math.max(16, Math.min(vh - 16, wp.y)),
        visible: true,
        label: wp.label,
        clicking: false,
      };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 340));
    }
  }

  async function openStageHtml(sess, { html, title = 'HTML Preview', filePath = null, stepLabel = 'Loaded HTML preview' }) {
    stagePages.set(sess.stageToken, { sessionId: sess.sessionId, html: String(html), title });
    sess.isLocalStage = true;
    sess.isStartPage = false;
    sess.stageHtml = String(html);
    sess.displayUrl = filePath ? String(filePath) : `${title}.html`;
    sess.title = title;
    sess.status = 'browsing';
    sess.consoleErrors = [];
    sess.highlight = null;
    const url = stageUrlFor(sess, title);
    sess.url = url;
    addStep(sess, 'open', stepLabel, sess.displayUrl);
    emit(sess, false);
    await navigate(sess, url);
    await waitForLoad(sess, 6000);
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    await scanLoadedPage(sess, snap, `Viewing ${title}`);
    return snap;
  }

  async function waitProcessExit(proc, timeoutMs) {
    if (!proc || proc.exitCode !== null || proc.killed) return;
    await new Promise(resolvePromise => {
      let done = false;
      const finish = () => { if (!done) { done = true; clearTimeout(t); proc.off('exit', finish); resolvePromise(); } };
      const t = setTimeout(finish, timeoutMs);
      t.unref?.();
      proc.once('exit', finish);
    });
  }

  async function closeSession(sessionId, { silent = false } = {}) {
    const sess = sessions.get(String(sessionId));
    if (!sess) return;
    sessions.delete(String(sessionId));
    stagePages.delete(sess.stageToken);
    if (sess.idleTimer) clearTimeout(sess.idleTimer);
    if (sess.screencastTimer) clearTimeout(sess.screencastTimer);
    if (sess.frameFlushTimer) clearTimeout(sess.frameFlushTimer);
    cancelFallbackCapture(sess);
    sess.screencastActive = false;
    sess.active = false;
    sess.status = 'idle';
    sess.highlight = null;
    sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
    const closeTimeout = sess.persistentProfile ? 1500 : 400;
    if (sess.browserCdp && !sess.browserCdp.closed) {
      try { await sess.browserCdp.call('Browser.close', {}, closeTimeout); } catch {}
    } else if (sess.cdp && !sess.cdp.closed) {
      try { await sess.cdp.call('Browser.close', {}, closeTimeout); } catch {}
    }
    try { sess.cdp?.close(); } catch {}
    try { sess.browserCdp?.close(); } catch {}
    if (sess.proc) {
      if (sess.persistentProfile) {
        // Give Chromium a moment to flush SQLite cookie/storage files cleanly before signaling.
        await waitProcessExit(sess.proc, 1800);
      }
      const pid = sess.proc.pid;
      if (sess.proc.exitCode === null) {
        try { sess.proc.kill(); } catch {}
        await waitProcessExit(sess.proc, sess.persistentProfile ? 900 : 400);
      }
      if (sess.proc.exitCode === null) {
        if (process.platform === 'win32' && Number.isInteger(pid) && pid > 0) {
          let alive = false;
          try { process.kill(pid, 0); alive = true; } catch { alive = false; }
          if (alive) {
            try { spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: 5000 }); } catch {}
          }
        } else {
          try { sess.proc.kill('SIGKILL'); } catch {}
          await waitProcessExit(sess.proc, 500);
        }
      }
    }
    if (sess.profileDir) {
      if (sess.persistentProfile) {
        try { rmSync(join(sess.profileDir, 'DevToolsActivePort'), { force: true }); } catch {}
        if (!sess.proc || sess.proc.exitCode !== null) {
          await preparePersistentProfile(sess.profileDir, { reapOrphanHeadless: false }).catch(() => {});
        }
      } else {
        const userDataDir = sess.profileDir;
        setTimeout(() => { try { rmSync(userDataDir, { recursive: true, force: true }); } catch {} }, 800).unref?.();
        setTimeout(() => { try { rmSync(userDataDir, { recursive: true, force: true }); } catch {} }, 3000).unref?.();
      }
    }
    if (!silent) emit(sess, false);
  }

  async function stopNativeSignIn({ emitInactive = false } = {}) {
    const cur = nativeSignIn;
    if (!cur) return null;
    nativeSignIn = null;
    const proc = cur.proc;
    if (proc && proc.exitCode === null) {
      try { proc.kill(); } catch {}
      await waitProcessExit(proc, 2000);
      if (process.platform === 'win32' && Number.isInteger(proc.pid) && proc.pid > 0 && proc.exitCode === null) {
        try { spawnSync('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: 5000 }); } catch {}
      }
    }
    if (emitInactive) {
      publish({
        sessionId: cur.sessionId,
        active: false,
        status: 'idle',
        url: 'about:blank',
        displayUrl: '',
        title: 'Automation Browser',
        isLocalStage: false,
        isStartPage: false,
        persistent: true,
        nativeSignIn: null,
        stageHtml: null,
        viewport: { ...VIEWPORT_PRESETS.desktop },
        cursor: { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
        highlight: null,
        tabs: [],
        activeTabId: null,
        steps: [],
        consoleErrors: [],
        updatedAt: Date.now(),
      });
    }
    return cur;
  }

  const startPageDataUrl = `data:text/html;charset=utf-8,${encodeURIComponent(renderAutomationStartHtml())}`;

  async function openInteractiveImpl(sessionId, { url = null, workspacePath = null } = {}) {
    if (nativeSignIn) {
      nativeSignIn.sessionId = String(sessionId || nativeSignIn.sessionId);
      const view = nativeSignInView(nativeSignIn.sessionId);
      if (view) publish(view);
      return view;
    }
    const sess = await ensureSession(sessionId);
    const raw = String(url ?? '').trim();
    if (raw) {
      const checked = validateBrowserTarget(raw, {
        hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
        forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
        workspacePath,
      });
      sess.isLocalStage = false;
      sess.isStartPage = false;
      sess.stageHtml = null;
      sess.url = checked.url;
      sess.displayUrl = checked.displayUrl;
      sess.status = 'browsing';
      sess.consoleErrors = [];
      sess.highlight = null;
      sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
      emit(sess, false);
      await navigate(sess, checked.url);
      await waitForLoad(sess, 9000);
      try {
        const meta = await evaluate(sess, '({ url: location.href, title: document.title })');
        if (meta?.url) { sess.url = meta.url; sess.displayUrl = meta.url; }
        if (meta?.title) sess.title = meta.title;
      } catch { /* ignore */ }
    } else if (!sess.navigated || sess.url === 'about:blank') {
      sess.isLocalStage = false;
      sess.isStartPage = true;
      sess.stageHtml = null;
      sess.url = 'about:blank';
      sess.displayUrl = '';
      sess.title = 'Automation Browser';
      sess.status = 'browsing';
      sess.highlight = null;
      sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
      await navigate(sess, startPageDataUrl);
      await waitForLoad(sess, 4000);
    }
    await captureFrame(sess);
    emit(sess, true);
    return publicView(sess, true);
  }

  return {
    available() {
      return findBrowserImpl();
    },

    getStagePage(stageToken) {
      return stagePages.get(String(stageToken)) ?? null;
    },

    getState(sessionId) {
      if (nativeSignIn && String(sessionId) === nativeSignIn.sessionId) {
        return nativeSignInView(sessionId);
      }
      const sess = sessions.get(String(sessionId));
      return sess ? publicView(sess, true) : null;
    },

    hasActiveSession(sessionId) {
      if (nativeSignIn) return true;
      const direct = sessions.get(String(sessionId));
      if (direct?.active) return true;
      if (!persistentProfileDir) return false;
      return [...sessions.values()].some(s => s.persistentProfile && s.active && !s.isStartPage && s.url && s.url !== 'about:blank');
    },

    openInteractive(sessionId, opts) {
      return openInteractiveImpl(sessionId, opts);
    },

    async openNativeSignIn(sessionId, { url = null, workspacePath = null } = {}) {
      if (!persistentProfileDir) {
        throw new Error('Persistent Automation Browser profile is not configured.');
      }
      const id = String(sessionId || 'default');
      if (nativeSignIn) {
        nativeSignIn.sessionId = id;
        const view = nativeSignInView(id);
        if (view) publish(view);
        return view;
      }
      const found = findBrowserImpl();
      if (!found.found || !found.path) {
        throw new Error('No Chrome, Microsoft Edge, or Chromium browser was found on this computer.');
      }

      const existing = sessions.get(id) ?? [...sessions.values()].find(s => s.persistentProfile) ?? null;
      let targetUrl = 'https://accounts.google.com';
      let returnUrl = null;
      const raw = String(url ?? '').trim();
      if (raw) {
        const checked = validateBrowserTarget(raw, {
          hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
          forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
          workspacePath,
        });
        targetUrl = checked.url;
        returnUrl = checked.url;
      } else if (existing && !existing.isLocalStage && !existing.isStartPage && existing.url && /^https?:\/\//i.test(existing.url)) {
        targetUrl = existing.url;
        returnUrl = existing.url;
      }

      // Cleanly close any headless CDP instance first so Chromium releases the profile lock and flushes cookies.
      const { profileDir: activePersistentDir } = storageForBrowser(found.path);
      await runLifecycle(async () => {
        const persistentIds = [...sessions.values()].filter(s => s.persistentProfile).map(s => s.sessionId);
        for (const sid of persistentIds) {
          await closeSession(sid, { silent: true });
        }
        await preparePersistentProfile(activePersistentDir);
      });

      // Launch the real, unmodified browser window with NO headless or remote-debugging flags so Google Sign-In,
      // passkeys, 2FA, and strict SSO work natively.
      const args = [
        `--user-data-dir=${activePersistentDir}`,
        '--no-first-run',
        '--no-default-browser-check',
        ...(process.platform === 'linux' ? ['--password-store=basic'] : []),
        targetUrl,
      ];
      const proc = spawnImpl(found.path, args, { stdio: 'ignore', detached: false });
      const state = {
        sessionId: id,
        proc,
        returnUrl,
        browserName: found.name || 'Chrome',
        startedAt: Date.now(),
        reconnecting: false,
      };
      nativeSignIn = state;

      const view = nativeSignInView(id);
      if (view) publish(view);

      proc.once('exit', () => {
        if (nativeSignIn !== state || state.reconnecting) return;
        nativeSignIn = null;
        // Reconnect the embedded Automation Browser automatically with the freshly saved cookies/logins.
        setTimeout(() => {
          void openInteractiveImpl(state.sessionId, { url: state.returnUrl }).catch(() => {});
        }, 250).unref?.();
      });

      return view;
    },

    async finishNativeSignIn(sessionId) {
      const id = String(sessionId || nativeSignIn?.sessionId || 'default');
      const cur = nativeSignIn;
      if (!cur) {
        return openInteractiveImpl(id);
      }
      cur.reconnecting = true;
      const returnUrl = cur.returnUrl;
      await stopNativeSignIn({ emitInactive: false });
      await sleep(200);
      return openInteractiveImpl(id, { url: returnUrl });
    },

    async clearProfile() {
      await stopNativeSignIn({ emitInactive: true });
      const persistentIds = [...sessions.values()].filter(s => s.persistentProfile).map(s => s.sessionId);
      for (const sid of persistentIds) {
        await closeSession(sid);
      }
      const dirsToClear = new Set([persistentProfileDir, storageForBrowser(findBrowserImpl()?.path).profileDir].filter(Boolean));
      for (const dir of dirsToClear) {
        if (!existsSync(dir)) continue;
        for (let attempt = 0; attempt < 5; attempt++) {
          try {
            rmSync(dir, { recursive: true, force: true });
            if (!existsSync(dir)) break;
          } catch { /* wait briefly for OS handles to release */ }
          await sleep(180);
        }
      }
      return { cleared: true };
    },

    async close(sessionId) {
      if (!sessionId || (nativeSignIn && String(sessionId) === nativeSignIn.sessionId)) {
        await stopNativeSignIn({ emitInactive: true });
      }
      if (sessionId) await closeSession(sessionId);
      else await Promise.allSettled([...sessions.keys()].map(id => closeSession(id)));
    },

    async interact(sessionId, input = {}) {
      const id = String(sessionId);
      const sess = sessions.get(id) ?? adoptPersistentSession(id);
      if (!sess || !sess.active || !sess.cdp || sess.cdp.closed) {
        throw new Error('No active browser session to interact with.');
      }
      const run = async () => {
        await sess.switchChain;
        if (!sess.active || !sess.cdp || sess.cdp.closed) {
          throw new Error('No active browser session to interact with.');
        }
        touchIdle(sess);
        await ensureScreencast(sess);

        const type = String(input.type ?? '').trim();
        const vw = Math.max(1, sess.viewport?.width || 1280);
        const vh = Math.max(1, sess.viewport?.height || 800);
        const clampX = v => Math.max(0, Math.min(vw, Math.round(Number(v) || 0)));
        const clampY = v => Math.max(0, Math.min(vh, Math.round(Number(v) || 0)));
        const modifiers = Math.max(0, Math.min(15, Number(input.modifiers) || 0));
        const button = ['left', 'middle', 'right'].includes(input.button) ? input.button : 'left';
        const buttons = Number.isFinite(Number(input.buttons)) ? Number(input.buttons) : (button === 'left' ? 1 : button === 'right' ? 2 : 4);
        const clickCount = Math.max(1, Math.min(3, Number(input.clickCount) || 1));

        // Clear the AI pointer/highlight overlay as soon as the user interacts directly.
        let clearedOverlay = false;
        if (type !== 'mousemove' && (sess.highlight || sess.cursor.visible)) {
          sess.highlight = null;
          sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
          clearedOverlay = true;
        }

        let fallbackDelayMs = 180;

        if (type === 'click') {
          const x = clampX(input.x);
          const y = clampY(input.y);
          await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', modifiers });
          await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button, buttons, clickCount, modifiers });
          await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button, buttons: 0, clickCount, modifiers });
        } else if (type === 'mousedown') {
          const x = clampX(input.x);
          const y = clampY(input.y);
          await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', modifiers });
          await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button, buttons, clickCount, modifiers });
          fallbackDelayMs = 0;
        } else if (type === 'mouseup') {
          const x = clampX(input.x);
          const y = clampY(input.y);
          await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button, buttons: 0, clickCount, modifiers });
        } else if (type === 'mousemove') {
          const x = clampX(input.x);
          const y = clampY(input.y);
          await sess.cdp.send('Input.dispatchMouseEvent', {
            type: 'mouseMoved',
            x,
            y,
            button: buttons ? button : 'none',
            buttons,
            modifiers,
          });
          fallbackDelayMs = 0;
        } else if (type === 'wheel') {
          const x = clampX(input.x);
          const y = clampY(input.y);
          const deltaX = Math.max(-2400, Math.min(2400, Number(input.deltaX) || 0));
          const deltaY = Math.max(-2400, Math.min(2400, Number(input.deltaY) || 0));
          await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseWheel', x, y, deltaX, deltaY, modifiers });
          fallbackDelayMs = 160;
        } else if (type === 'text') {
          const text = String(input.text ?? '');
          if (text) {
            await sess.cdp.send('Input.insertText', { text });
          }
          fallbackDelayMs = 140;
        } else if (type === 'key') {
          const spec = keySpec(input.key, input.code, Number(input.keyCode) || 0);
          const commands = editingCommandsForKey(input.key, modifiers);
          const hasAccel = (modifiers & (1 | 2 | 4)) !== 0;
          const downType = spec.text && !hasAccel ? 'keyDown' : 'rawKeyDown';
          await sess.cdp.send('Input.dispatchKeyEvent', {
            type: downType,
            key: spec.key,
            code: spec.code,
            windowsVirtualKeyCode: spec.windowsVirtualKeyCode,
            nativeVirtualKeyCode: spec.windowsVirtualKeyCode,
            modifiers,
            ...(spec.text && !hasAccel ? { text: spec.text, unmodifiedText: spec.text } : {}),
            ...(commands ? { commands } : {}),
          });
          await sess.cdp.send('Input.dispatchKeyEvent', {
            type: 'keyUp',
            key: spec.key,
            code: spec.code,
            windowsVirtualKeyCode: spec.windowsVirtualKeyCode,
            nativeVirtualKeyCode: spec.windowsVirtualKeyCode,
            modifiers,
          });
          fallbackDelayMs = spec.key === 'Enter' ? 220 : 140;
        } else if (type === 'reload') {
          await sess.cdp.send('Page.reload', {});
          fallbackDelayMs = 300;
        } else if (type === 'back') {
          const hist = await sess.cdp.send('Page.getNavigationHistory', {});
          const idx = Number(hist?.currentIndex ?? 0);
          const entry = Array.isArray(hist?.entries) && idx > 0 ? hist.entries[idx - 1] : null;
          if (entry?.id !== undefined) {
            await sess.cdp.send('Page.navigateToHistoryEntry', { entryId: entry.id });
          }
          fallbackDelayMs = 260;
        } else if (type === 'forward') {
          const hist = await sess.cdp.send('Page.getNavigationHistory', {});
          const idx = Number(hist?.currentIndex ?? 0);
          const entry = Array.isArray(hist?.entries) && idx + 1 < hist.entries.length ? hist.entries[idx + 1] : null;
          if (entry?.id !== undefined) {
            await sess.cdp.send('Page.navigateToHistoryEntry', { entryId: entry.id });
          }
          fallbackDelayMs = 260;
        } else if (type === 'navigate') {
          const checked = validateBrowserTarget(input.url, {
            hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
            forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
          });
          sess.isLocalStage = false;
          sess.isStartPage = false;
          sess.stageHtml = null;
          sess.url = checked.url;
          sess.displayUrl = checked.displayUrl;
          sess.status = 'browsing';
          sess.consoleErrors = [];
          sess.highlight = null;
          emit(sess, false);
          await navigate(sess, checked.url);
          fallbackDelayMs = 450;
        } else if (type === 'newTab') {
          let targetUrl = startPageDataUrl;
          if (input.url && String(input.url).trim()) {
            const checked = validateBrowserTarget(input.url, {
              hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
              forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
            });
            targetUrl = checked.url;
          }
          if (sess.browserCdp && !sess.browserCdp.closed) {
            await sess.browserCdp.send('Target.createTarget', { url: targetUrl });
            await sleep(80);
            await sess.switchChain;
          }
          fallbackDelayMs = 220;
        } else if (type === 'switchTab') {
          const targetId = String(input.targetId ?? '').trim();
          if (targetId && sess.tabs.some(t => t.targetId === targetId)) {
            await queueSwitchTarget(sess, targetId, { isPopup: false });
          }
          fallbackDelayMs = 120;
        } else if (type === 'closeTab') {
          const targetId = String(input.targetId ?? '').trim();
          if (targetId && sess.tabs.length > 1 && sess.tabs.some(t => t.targetId === targetId) && sess.browserCdp && !sess.browserCdp.closed) {
            await sess.browserCdp.send('Target.closeTarget', { targetId }).catch(() => {});
            await sleep(60);
            await sess.switchChain;
          }
          fallbackDelayMs = 120;
        } else {
          throw new Error(`Unsupported browser interaction type: "${type}".`);
        }

        if (clearedOverlay) emit(sess, false);
        if (fallbackDelayMs > 0) scheduleFallbackCapture(sess, fallbackDelayMs);
        return publicView(sess, false);
      };

      const next = (sess.inputChain ?? Promise.resolve()).then(run, run);
      sess.inputChain = next.catch(() => {});
      return next;
    },

    async search(sessionId, { query, maxResults = 8 }, signal) {
      const q = String(query ?? '').trim();
      if (!q) throw new Error('Provide a search query.');
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      addStep(sess, 'search', `Searching "${q.slice(0, 48)}"`);
      emit(sess, false);
      const found = await searcher.search({ query: q, maxResults }, signal);
      const sources = found.sources ?? [];
      const html = renderSearchResultsHtml(q, sources);
      stagePages.set(sess.stageToken, { sessionId: sess.sessionId, html, title: `${q} — Search` });
      sess.isLocalStage = false;
      sess.stageHtml = null;
      sess.displayUrl = `search://${q}`;
      sess.title = `${q} — Web Search`;
      sess.consoleErrors = [];
      await navigate(sess, stageUrlFor(sess, q));
      await waitForLoad(sess, 4000);
      const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
      await scanLoadedPage(sess, snap, `Results for "${q.slice(0, 28)}"`);
      return {
        query: q,
        sources,
        snapshot: snap,
        text: formatSnapshotForModel(snap, sess.consoleErrors),
      };
    },

    async open(sessionId, { url, html, title, workspacePath = null }) {
      const sess = await ensureSession(sessionId);
      if (typeof html === 'string' && html.trim()) {
        const snap = await openStageHtml(sess, { html, title: title || 'HTML Design', stepLabel: `Opened ${title || 'HTML preview'}` });
        return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
      }
      const raw = String(url ?? '').trim();
      if (raw.toLowerCase() === 'current' || raw.toLowerCase() === 'current_page') {
        if (sess.url && sess.url !== 'about:blank' && !sess.isStartPage) {
          const snap = await takeSnapshot(sess);
          return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
        }
        throw new Error('No website is open in the Automation Browser yet. Pass a URL to open, or ask the user to navigate to a site first.');
      }
      if (workspacePath && raw && !/^https?:\/\//i.test(raw)) {
        const root = realpathSync(workspacePath);
        const candidate = resolve(root, raw);
        if (existsSync(candidate)) {
          const real = realpathSync(candidate);
          if ((real === root || real.startsWith(root + sep)) && /\.html?$/i.test(extname(real))) {
            const fileHtml = readFileSync(real, 'utf8');
            const snap = await openStageHtml(sess, { html: fileHtml, title: title || raw, filePath: raw, stepLabel: `Opened ${raw}` });
            return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
          }
        }
      }
      const checked = validateBrowserTarget(raw, {
        hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
        forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
        workspacePath,
      });
      sess.isLocalStage = false;
      sess.isStartPage = false;
      sess.stageHtml = null;
      sess.url = checked.url;
      sess.displayUrl = checked.displayUrl;
      sess.status = 'browsing';
      sess.consoleErrors = [];
      sess.highlight = null;
      addStep(sess, 'open', `Opening ${checked.displayUrl.slice(0, 60)}`);
      emit(sess, false);
      await navigate(sess, checked.url);
      await waitForLoad(sess, 9000);
      const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
      if (snap) {
        sess.title = snap.title || sess.title;
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
      await scanLoadedPage(sess, snap, 'Reading page');
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async snapshot(sessionId) {
      const sess = await ensureSession(sessionId);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors), frame: sess.frame };
    },

    async hover(sessionId, { ref, x, y }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      const target = await resolveTarget(sess, { ref, x, y });
      const desc = target.label ? `"${target.label.slice(0, 32)}"` : `@${target.ref}`;
      addStep(sess, 'hover', `Checking ${desc}`);
      await glideCursor(sess, target, `Checking ${desc}${target.ref ? ` · @${target.ref}` : ''}`, 'inspect');
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async click(sessionId, { ref, x, y, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref, x, y });
      if (mode === 'plan' && (target.tag === 'button' || target.type === 'submit') && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks submitting external buttons or forms.');
      }
      const prevUrl = sess.url;
      const desc = target.label ? `"${target.label.slice(0, 32)}"` : `@${target.ref}`;
      addStep(sess, 'click', `Clicking ${desc}`);
      const { cx, cy } = await glideCursor(sess, target, `Clicking ${desc}${target.ref ? ` · @${target.ref}` : ''}`, 'inspect');
      sess.cursor = { ...sess.cursor, clicking: true, clickSeq: (sess.cursor.clickSeq ?? 0) + 1 };
      emit(sess, false);
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 });
      await sleep(90);
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: cx, y: cy, button: 'left', clickCount: 1 });
      if (animationDelayMs > 50) await sleep(Math.min(animationDelayMs, 260));
      sess.cursor = { ...sess.cursor, clicking: false };
      await sleep(80);
      await sess.switchChain;
      await waitForLoad(sess, 4500);
      await sess.switchChain;
      const snap = await takeSnapshot(sess);
      if (snap?.url && snap.url !== prevUrl && !sess.isLocalStage) {
        sess.highlight = null;
        await scanLoadedPage(sess, snap, null);
      }
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async type(sessionId, { ref, text, submit = false, clear = true, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      if (mode === 'plan' && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks typing into external web forms.');
      }
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref });
      if (target.type === 'password') {
        throw new Error('Typing into password fields is blocked for safety.');
      }
      const desc = target.label ? `"${target.label.slice(0, 28)}"` : `@${target.ref}`;
      addStep(sess, 'type', `Typing into ${desc}`);
      const { cx, cy } = await glideCursor(sess, target, `Typing in ${desc}`, 'inspect');
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 });
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: cx, y: cy, button: 'left', clickCount: 1 });
      if (clear && target.ref) {
        await evaluate(sess, `(() => {
          const el = document.querySelector('[data-strata-ref="${target.ref}"]');
          if (el && ('value' in el)) { el.focus(); el.value = ''; el.dispatchEvent(new Event('input', { bubbles: true })); }
        })()`);
      }
      await sess.cdp.send('Input.insertText', { text: String(text ?? '') });
      if (submit) {
        const enter = keySpec('Enter');
        await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', ...enter });
        await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...enter });
        await waitForLoad(sess, 5000);
      } else {
        await sleep(160);
      }
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async press(sessionId, { key }) {
      const sess = await ensureSession(sessionId);
      const spec = keySpec(key);
      if (/^(PageDown|PageUp|ArrowDown|ArrowUp|Home|End| )$/i.test(spec.key)) {
        sess.highlight = null;
      }
      addStep(sess, 'press', `Pressing ${spec.key}`);
      await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', ...spec });
      await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...spec });
      await sleep(220);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async scroll(sessionId, { direction = 'down', amount = 520, ref = null }) {
      const sess = await ensureSession(sessionId);
      if (ref) {
        const target = await resolveTarget(sess, { ref });
        addStep(sess, 'scroll', `Scrolling to @${target.ref}`);
        await glideCursor(sess, target, `Scrolled to @${target.ref}`, 'inspect');
      } else {
        sess.highlight = null;
        const dy = direction === 'up' ? -Math.abs(amount) : direction === 'top' ? -999999 : direction === 'bottom' ? 999999 : Math.abs(amount);
        addStep(sess, 'scroll', `Scrolling ${direction}`);
        await evaluate(sess, `window.scrollBy({ top: ${Number(dy)}, behavior: 'instant' })`);
        await sleep(200);
      }
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async setViewport(sessionId, { preset = 'desktop', width, height }) {
      const sess = await ensureSession(sessionId);
      const base = VIEWPORT_PRESETS[preset] ?? VIEWPORT_PRESETS.desktop;
      const w = Number.isInteger(width) && width >= 320 && width <= 1920 ? width : base.width;
      const h = Number.isInteger(height) && height >= 320 && height <= 1600 ? height : base.height;
      sess.viewport = { width: w, height: h, preset: VIEWPORT_PRESETS[preset] ? preset : 'custom' };
      addStep(sess, 'viewport', `Viewport ${w}×${h} (${sess.viewport.preset})`);
      await sess.cdp.send('Emulation.setDeviceMetricsOverride', {
        width: w,
        height: h,
        deviceScaleFactor: 1,
        mobile: preset === 'mobile' || preset === 'tablet' || w < 768,
      });
      await ensureScreencast(sess, true);
      await sleep(160);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async inspectDesign(sessionId) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      addStep(sess, 'inspect', `Auditing layout & contrast (${sess.viewport.width}×${sess.viewport.height})`);
      emit(sess, false);
      await evaluate(sess, SNAPSHOT_EXPRESSION);
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      const sweepTargets = [
        ...(audit?.issues ?? []).slice(0, 3).map(i => ({
          label: i.kind === 'low-contrast' ? 'Contrast issue' : i.kind === 'horizontal-overflow' ? 'Overflow detected' : 'Checking issue',
          tone: 'warn',
          rect: i.rect,
        })),
        ...(audit?.regions ?? []).slice(0, 3).map(r => ({
          label: `Checking ${r.label.toLowerCase()}`,
          tone: 'inspect',
          rect: r.rect,
        })),
      ].slice(0, 4);

      for (const item of sweepTargets) {
        if (!item.rect) continue;
        const center = {
          x: Math.round(item.rect.x + item.rect.width / 2),
          y: Math.round(item.rect.y + Math.min(item.rect.height, 140) / 2),
        };
        await glideCursor(sess, { rect: item.rect, center }, item.label, item.tone);
      }

      sess.highlight = audit?.issues?.[0]?.rect
        ? { ...audit.issues[0].rect, label: audit.issues[0].summary.slice(0, 48), tone: 'warn' }
        : { x: 16, y: 16, width: sess.viewport.width - 32, height: Math.min(80, sess.viewport.height - 32), label: 'Visual audit passed', tone: 'ok' };

      await captureFrame(sess);
      const llmFrame = await captureLlmFrame(sess);
      emit(sess, true);
      return {
        audit,
        frame: sess.frame,
        llmFrame,
        text: formatDesignAuditForModel(audit, sess.consoleErrors),
      };
    },

    async updateHtml(sessionId, { html, title = 'Improved Design', filePath = null, workspacePath = null, mode = 'manual' }) {
      const content = String(html ?? '');
      if (!content.trim()) throw new Error('Provide the updated HTML content.');
      const sess = await ensureSession(sessionId);
      sess.status = 'updating';
      let savedRelative = null;
      if (filePath && workspacePath && mode !== 'plan') {
        const root = realpathSync(workspacePath);
        const full = resolve(root, String(filePath));
        const parent = resolve(full, '..');
        if ((full === root || full.startsWith(root + sep)) && existsSync(parent)) {
          writeFileSync(full, content, 'utf8');
          savedRelative = String(filePath);
        }
      }
      const snap = await openStageHtml(sess, {
        html: content,
        title,
        filePath: savedRelative,
        stepLabel: `Updated ${savedRelative || title}`,
      });
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      await captureFrame(sess);
      emit(sess, true);
      return {
        snapshot: snap,
        audit,
        savedFile: savedRelative,
        frame: sess.frame,
        text: [
          `Live HTML updated in sidebar (${title}${savedRelative ? ` -> ${savedRelative}` : ''}).`,
          formatDesignAuditForModel(audit, sess.consoleErrors),
          '',
          formatSnapshotForModel(snap, sess.consoleErrors),
        ].join('\n'),
      };
    },
  };
}
