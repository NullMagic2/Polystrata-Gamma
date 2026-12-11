/** Native controls for the desktop window and its browser fallback. */
import { execFile, spawn } from 'node:child_process';
import { externalEnvironment } from './external-env.mjs';
import { createWindowBridge } from './window-bridge.mjs';

const BRIDGE_URL = /^http:\/\/127\.0\.0\.1:\d+$/;
const MODES = new Set(['window', 'browser']);

/** Browsers and openers to try, in order, when the address of the page is opened for the person. */
export const OPENERS = [['xdg-open'], ['gio', 'open'], ['sensible-browser'], ['x-www-browser'], ['firefox'], ['chromium'], ['google-chrome']];

/**
 * Start one opener and say whether it took the address: false when the program is missing or ends with an error within a couple of
 * seconds. xdg-open often stays running until the browser closes, so a program that is still running counts as success.
 */
export function startOpener(command, args, { spawnProcess = spawn, env = externalEnvironment(), settleMs = 2500 } = {}) {
  return new Promise(resolve => {
    let child;
    try { child = spawnProcess(command, args, { detached: true, stdio: 'ignore', env }); } catch { return resolve(false); }
    let done = false;
    const finish = value => { if (!done) { done = true; clearTimeout(timer); resolve(value); } };
    const timer = setTimeout(() => { try { child.unref?.(); } catch { /* ignore */ } finish(true); }, settleMs);
    child.on('error', () => finish(false));
    child.on('exit', code => finish(code === 0));
  });
}

export async function openInBrowser(url, { openers = OPENERS, start = startOpener } = {}) {
  for (const [command, ...rest] of openers) if (await start(command, [...rest, url])) return true;
  return false;
}

/** One desktop notification (notify-send), best effort: no notification daemon or no notify-send is not an error. */
export function sendNotification(message, { run = execFile, env = externalEnvironment() } = {}) {
  return new Promise(resolve => {
    try { run('notify-send', ['--app-name=PolyStrata', '--icon=dialog-information', 'PolyStrata', message], { env, timeout: 5000 }, error => resolve(!error)); }
    catch { resolve(false); }
  });
}

export function createAppUi({ env = process.env, shutdown = () => {}, open = openInBrowser, notify = sendNotification, createBridge = createWindowBridge } = {}) {
  let mode = MODES.has(env.STRATA_UI_MODE) ? env.STRATA_UI_MODE : null;
  let reason = mode === 'browser' ? (env.STRATA_UI_REASON || 'chosen') : null;
  let bridge = null;
  const originalBridge = createBridge({ env });   // the older way: the shell passed the bridge in the environment

  return {
    get mode() { return mode; },
    /** What the page reads to decide what to show. */
    state: () => ({ mode, reason, canQuit: mode === 'browser', appUpdate: 'unavailable' }),
    async openHelper(sessionId, helperId, name) {
      const shell = mode === 'window' ? bridge ?? originalBridge : null;
      return shell?.openHelper ? shell.openHelper(sessionId, helperId, name) : { opened: false };
    },
    /** The window process hands over its window-control bridge (a loopback address and a token). */
    setBridge({ url, token } = {}) {
      if (typeof url !== 'string' || !BRIDGE_URL.test(url) || typeof token !== 'string' || token.length < 16) throw new Error('That is not a bridge address.');
      bridge = createBridge({ env: { STRATA_SHELL_BRIDGE: url, STRATA_SHELL_TOKEN: token } });
      return true;
    },
    /** Open the page in the default browser without changing the mode (a second start while PolyStrata runs). */
    openPage: url => open(url),
    /** The shell moves everyone to a browser tab: the window could not start or has stopped. */
    async switchToBrowser({ url, reason: why = 'window-failed', notice = '', openPage = true } = {}) {
      mode = 'browser'; reason = String(why).slice(0, 40); bridge = null;
      const opened = openPage && url ? await open(url) : false;
      if (notice) void notify(notice);
      return { mode, reason, opened };
    },
    /** The "Quit PolyStrata" menu entry: only in browser mode, where closing the tab leaves the engine running. */
    quit() {
      if (mode !== 'browser') return { ok: false, status: 409, error: 'Close the PolyStrata window to quit.' };
      setImmediate(() => void shutdown());
      return { ok: true, status: 202 };
    },
  };
}
