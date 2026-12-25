import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createVisualBrowserManager, validateBrowserTarget, readDevToolsPortFile, preparePersistentProfile, resolveBrowserStoragePaths } from '../server/visual-browser.mjs';
import {
  extractLatestHtmlFromHistory,
  shouldUseVisualBrowser,
  executeVisualBrowserTool,
} from '../server/visual-browser-tools.mjs';
import { findBrowser } from '../server/agent/browser-probe.mjs';

test('a browser that hands its start to a new process (pending update) is found through DevToolsActivePort', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-port-'));
  try {
    assert.equal(readDevToolsPortFile(dir), null, 'no file yet');
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n/devtools/browser/40d82284-de39-4693-98e5-5cd3e4a0622d', 'utf8');
    assert.equal(readDevToolsPortFile(dir), 'ws://127.0.0.1:60517/devtools/browser/40d82284-de39-4693-98e5-5cd3e4a0622d');
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n', 'utf8');                       // half written: not an address yet
    assert.equal(readDevToolsPortFile(dir), null);
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n/somewhere/else', 'utf8');        // only the browser endpoint is taken
    assert.equal(readDevToolsPortFile(dir), null);
    const src = readFileSync(new URL('../server/visual-browser.mjs', import.meta.url), 'utf8');
    assert.match(src, /if \(code === 0\) return;/, 'an exit with code 0 is a hand-over, not a failure');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('validateBrowserTarget blocks cloud metadata, internal PolyStrata ports, and outside-workspace file:// URLs', () => {
  const ws = mkdtempSync(join(tmpdir(), 'strata-vb-ws-'));
  const insideHtml = join(ws, 'index.html');
  writeFileSync(insideHtml, '<!doctype html><html><body>ok</body></html>', 'utf8');
  try {
    assert.throws(() => validateBrowserTarget('http://169.254.169.254/latest/meta-data'), /metadata/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18791/api/chats', { hostPort: 18791 }), /internal API/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18500/v1/models', { hostPort: 18791, forbiddenPorts: [18500] }), /internal PolyStrata engine/);
    assert.throws(() => validateBrowserTarget('javascript:alert(1)'), /Unsupported browser protocol/);
    assert.throws(() => validateBrowserTarget('file:///C:/Windows/win.ini', { workspacePath: ws }), /outside|not exist/i);

    const allowedStage = validateBrowserTarget('http://127.0.0.1:18791/api/visual-browser/stage/abcdef1234567890', { hostPort: 18791 });
    assert.match(allowedStage.url, /\/api\/visual-browser\/stage\//);

    const allowedLocal = validateBrowserTarget('index.html', { workspacePath: ws });
    assert.equal(allowedLocal.displayUrl, 'index.html');
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});

test('shouldUseVisualBrowser detects search, URL browsing, and visual HTML design prompts while ignoring plain chat', () => {
  assert.equal(shouldUseVisualBrowser({ message: 'What is your name?' }), false);
  assert.equal(shouldUseVisualBrowser({ message: 'Explain binary search in Python' }), false);
  assert.equal(shouldUseVisualBrowser({ message: 'Search for WebGPU browser support and check the top page' }), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Visually improve the HTML design in the sidebar' }), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Open https://example.com and check the heading' }), true);

  const history = [
    { role: 'assistant', content: 'Here is the page:\n```html\n<!doctype html><html><body><h1>Hi</h1></body></html>\n```' },
  ];
  assert.equal(extractLatestHtmlFromHistory(history)?.includes('<h1>Hi</h1>'), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Check mobile responsive view and contrast in the browser', history }), true);

  const clientSrc = readFileSync(new URL('../src/lib/client.ts', import.meta.url), 'utf8');
  assert.match(clientSrc, /'browser-view'/, 'EventSource registers browser-view SSE listener');
});

test('headless CDP visual browser opens staged HTML, snapshots @eN refs, glides cursor, clicks, and audits contrast/overflow', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const http = await import('node:http');
  const events = [];
  const frames = [];
  let manager;
  const server = http.createServer((req, res) => {
    const pathname = req.url.split('?')[0];
    if (pathname === '/popup') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end('<!doctype html><html><head><title>Target Files</title></head><body style="margin:0;padding:24px;font-family:sans-serif"><h1>Target Files Manager</h1><p>Popup loaded cleanly.</p></body></html>');
      return;
    }
    const m = /^\/api\/visual-browser\/stage\/([a-f0-9]+)$/.exec(pathname);
    if (m && manager) {
      const page = manager.getStagePage(m[1]);
      if (page) {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        res.end(page.html);
        return;
      }
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  manager = createVisualBrowserManager({
    hostPort: () => port,
    publish: ev => events.push(ev),
    publishFrame: fr => frames.push(fr),
    animationDelayMs: 10,
  });

  try {
    const sampleHtml = `<!doctype html>
<html>
<head><title>Studio Test</title></head>
<body style="margin:0;padding:24px;background:#ffffff;color:#111827;font-family:sans-serif">
  <h1>Interactive Counter</h1>
  <p style="color:#e5e7eb">Very faint text</p>
  <button id="inc" onclick="document.getElementById('out').textContent='Clicked!'">Run Action</button>
  <div id="out">Idle</div>
</body>
</html>`;

    const opened = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_open',
      args: { html: sampleHtml, title: 'Counter Page' },
    });
    assert.match(opened.text, /@e1 button "Run Action"/);
    assert.ok(events.some(e => e.active === true && e.frame?.startsWith('data:image/jpeg;base64,')));

    const audited = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_inspect_design',
      args: {},
    });
    assert.match(audited.text, /Low text contrast/i, 'flags #e5e7eb on #ffffff');

    const clicked = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_click',
      args: { ref: 'e1' },
    });
    assert.match(clicked.text, /Clicked!/, 'DOM updated after CDP mouse click on @e1');
    assert.ok(events.some(e => e.cursor?.visible === true && e.cursor?.label?.includes('@e1')));

    // Direct user interaction on forms (including password fields) without leaking typed text to steps
    const loginHtml = `<!doctype html>
<html>
<head><title>Login Form</title></head>
<body style="margin:0;padding:24px;font-family:sans-serif">
  <form onsubmit="event.preventDefault();document.getElementById('status').textContent=document.getElementById('user').value+':'+document.getElementById('pass').value.length;">
    <input id="user" type="text" style="position:absolute;left:40px;top:40px;width:240px;height:36px"/>
    <input id="pass" type="password" style="position:absolute;left:40px;top:96px;width:240px;height:36px"/>
    <button id="go" type="submit" style="position:absolute;left:40px;top:152px;width:120px;height:36px">Log in</button>
  </form>
  <div id="status" style="position:absolute;left:40px;top:210px">waiting</div>
</body>
</html>`;
    await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_open',
      args: { html: loginHtml, title: 'Login Form' },
    });

    const afterFocus = await manager.interact('s_test_vb', { type: 'click', x: 120, y: 58 });
    assert.equal(afterFocus.cursor.visible, false, 'direct user click clears the AI cursor overlay');
    await manager.interact('s_test_vb', { type: 'text', text: 'alice' });
    await manager.interact('s_test_vb', { type: 'key', key: 'Tab', code: 'Tab' });
    await manager.interact('s_test_vb', { type: 'text', text: 's3cr3t!' });
    await manager.interact('s_test_vb', { type: 'click', x: 90, y: 170 });

    const snapAfter = await manager.snapshot('s_test_vb');
    assert.match(snapAfter.text, /alice:7/, 'user can click, type into text + password fields, and submit form');
    const st = manager.getState('s_test_vb');
    assert.equal(JSON.stringify(st.steps).includes('s3cr3t!'), false, 'typed form text is never logged into browser steps');

    // Popup / new window support (e.g. clicking a window.open() icon like Plunet's "T" files button)
    const popupTriggerHtml = `<!doctype html>
<html>
<head><title>Job Dashboard</title></head>
<body style="margin:0;padding:24px;font-family:sans-serif">
  <button id="open-t" style="position:absolute;left:40px;top:40px;width:44px;height:44px" onclick="window.open('http://127.0.0.1:${port}/popup', '_blank', 'width=900,height=650')">T</button>
</body>
</html>`;
    await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_open',
      args: { html: popupTriggerHtml, title: 'Job Dashboard' },
    });
    const parentTabId = manager.getState('s_test_vb').activeTabId;
    await manager.interact('s_test_vb', { type: 'click', x: 60, y: 60 });
    // Wait briefly for Chrome to create and navigate the popup window
    for (let i = 0; i < 30; i++) {
      const cur = manager.getState('s_test_vb');
      if (cur.tabs.length >= 2 && cur.activeTabId !== parentTabId && cur.url.includes('/popup')) break;
      await new Promise(r => setTimeout(r, 80));
    }
    const popupState = manager.getState('s_test_vb');
    assert.equal(popupState.tabs.length, 2, 'clicking window.open creates a second tracked tab');
    assert.notEqual(popupState.activeTabId, parentTabId, 'visual browser automatically switches to the new popup window');
    const popupSnap = await manager.snapshot('s_test_vb');
    assert.match(popupSnap.text, /Target Files Manager/, 'popup window content is live and active');

    // Switch back to parent tab and close the popup cleanly
    const popupTabId = popupState.activeTabId;
    await manager.interact('s_test_vb', { type: 'switchTab', targetId: parentTabId });
    assert.equal(manager.getState('s_test_vb').activeTabId, parentTabId, 'can switch back to parent tab');
    await manager.interact('s_test_vb', { type: 'closeTab', targetId: popupTabId });
    assert.equal(manager.getState('s_test_vb').tabs.length, 1, 'closing popup tab leaves only the parent tab');
    assert.ok(frames.length > 0, 'separate publishFrame channel receives live frames');
  } finally {
    await manager.close();
    await new Promise(r => server.close(r));
  }
});

test('persistent Automation Browser keeps cookies across restarts, adopts across chats, and supports navigate/forward/newTab/clearProfile', async t => {
  const browser = findBrowser();
  if (!browser.found) {
    t.skip('No Chrome/Edge/Chromium installed in this environment');
    return;
  }

  const { createServer } = await import('node:http');
  const { mkdtempSync, existsSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const profileDir = mkdtempSync(join(tmpdir(), 'strata-autoprofile-test-'));

  const server = createServer((req, res) => {
    if (req.url === '/login') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(`<!doctype html><html><head><title>Account Portal</title></head><body>
        <h1>Account Portal</h1>
        <button id="signin" style="position:absolute;left:24px;top:64px;width:140px;height:36px" onclick="document.cookie='strata_auth=ok_42; max-age=3600; path=/'; document.getElementById('status').textContent='SIGNED_IN:' + document.cookie;">Sign In</button>
        <div id="status" style="margin-top:120px">STATUS:</div>
        <script>document.getElementById('status').textContent = 'COOKIE:' + (document.cookie || 'none');</script>
      </body></html>`);
      return;
    }
    if (req.url === '/page2') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end('<!doctype html><html><head><title>Dashboard Page 2</title></head><body><h1>Dashboard Page 2</h1></body></html>');
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const manager1 = createVisualBrowserManager({
    hostPort: () => 1,
    automationProfileDir: profileDir,
    animationDelayMs: 0,
  });
  let manager2 = null;

  try {
    // 1. User opens Automation Browser proactively -> starts on built-in start page
    const startState = await manager1.openInteractive('chat-A');
    assert.equal(startState.persistent, true);
    assert.equal(startState.isStartPage, true);
    assert.ok(startState.frame, 'start page renders a live frame');

    // 2. User navigates via address bar to /login and signs in (sets persistent cookie)
    await manager1.interact('chat-A', { type: 'navigate', url: `http://127.0.0.1:${port}/login` });
    for (let i = 0; i < 40; i++) {
      if (manager1.getState('chat-A')?.title === 'Account Portal') break;
      await new Promise(r => setTimeout(r, 80));
    }
    await manager1.interact('chat-A', { type: 'click', x: 90, y: 80 });
    const afterLogin = await manager1.snapshot('chat-A');
    assert.match(afterLogin.text, /strata_auth=ok_42/, 'cookie is set after user signs in');

    // 3. AI in a DIFFERENT chat adopts the live persistent session via url="current"
    assert.equal(manager1.hasActiveSession('chat-B'), true, 'persistent session visible across chats');
    const aiCurrent = await executeVisualBrowserTool(manager1, {
      sessionId: 'chat-B',
      name: 'browser_open',
      args: { url: 'current' },
    });
    assert.match(aiCurrent.text, /Account Portal/, 'AI reads user logged-in page via url="current"');
    assert.match(aiCurrent.text, /strata_auth=ok_42/);

    // 4. Back / Forward and New Tab controls work
    await manager1.interact('chat-B', { type: 'navigate', url: `http://127.0.0.1:${port}/page2` });
    for (let i = 0; i < 40; i++) {
      if (manager1.getState('chat-B')?.title === 'Dashboard Page 2') break;
      await new Promise(r => setTimeout(r, 80));
    }
    await manager1.interact('chat-B', { type: 'back' });
    for (let i = 0; i < 40; i++) {
      if (manager1.getState('chat-B')?.title === 'Account Portal') break;
      await new Promise(r => setTimeout(r, 80));
    }
    assert.match(manager1.getState('chat-B').url, /\/login/);
    await manager1.interact('chat-B', { type: 'forward' });
    for (let i = 0; i < 40; i++) {
      if (manager1.getState('chat-B')?.title === 'Dashboard Page 2') break;
      await new Promise(r => setTimeout(r, 80));
    }
    assert.match(manager1.getState('chat-B').url, /\/page2/);

    await manager1.interact('chat-B', { type: 'newTab' });
    assert.ok(manager1.getState('chat-B').tabs.length >= 2, 'newTab opens a second tab');

    // 5. Close browser cleanly (simulating app restart) and reopen with same automationProfileDir
    await manager1.close();
    assert.equal(existsSync(profileDir), true, 'persistent profile directory is preserved on close');

    manager2 = createVisualBrowserManager({
      hostPort: () => 1,
      automationProfileDir: profileDir,
      animationDelayMs: 0,
    });
    await manager2.openInteractive('chat-C', { url: `http://127.0.0.1:${port}/login` });
    const reopenedSnap = await manager2.snapshot('chat-C');
    assert.match(reopenedSnap.text, /COOKIE:strata_auth=ok_42/, 'persistent cookie survived closing and restarting Chromium');

    // 6. Clear browser data removes the persistent profile cleanly
    await manager2.clearProfile();
    assert.equal(existsSync(profileDir), false, 'clearProfile wipes persistent browser data');
  } finally {
    await manager1.close();
    if (manager2) await manager2.close();
    try { rmSync(profileDir, { recursive: true, force: true }); } catch {}
    await new Promise(r => server.close(r));
  }
});

test('openNativeSignIn launches unmodified real browser on persistent profile with zero headless/CDP flags', async () => {
  const { EventEmitter } = await import('node:events');
  const { mkdtempSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const profileDir = mkdtempSync(join(tmpdir(), 'strata-native-signin-test-'));
  const spawned = [];
  const published = [];

  const fakeSpawn = (bin, args, opts) => {
    const proc = Object.assign(new EventEmitter(), {
      pid: 42424,
      exitCode: null,
      killed: false,
      kill() {
        this.killed = true;
        this.exitCode = 0;
        queueMicrotask(() => this.emit('exit', 0));
      },
    });
    spawned.push({ bin, args, opts, proc });
    return proc;
  };

  const manager = createVisualBrowserManager({
    automationProfileDir: profileDir,
    findBrowserImpl: () => ({ found: true, name: 'Google Chrome', path: '/usr/bin/google-chrome' }),
    spawnImpl: fakeSpawn,
    publish: v => published.push(v),
    sweepOnInit: false,
  });

  try {
    const view = await manager.openNativeSignIn('chat-google');
    assert.equal(view.status, 'native-signin');
    assert.equal(view.nativeSignIn?.active, true);
    assert.equal(view.nativeSignIn?.browserName, 'Google Chrome');
    assert.equal(spawned.length, 1);

    const { bin, args } = spawned[0];
    assert.equal(bin, '/usr/bin/google-chrome');
    assert.ok(args.includes(`--user-data-dir=${profileDir}`), 'shares persistent automation profile dir');
    assert.ok(args.includes('https://accounts.google.com'), 'defaults to Google Sign-In URL');
    assert.equal(args.some(a => a.includes('headless')), false, 'must NOT pass --headless');
    assert.equal(args.some(a => a.includes('remote-debugging')), false, 'must NOT pass --remote-debugging-port');
    assert.equal(args.some(a => a.includes('AutomationControlled')), false, 'must NOT pass automation flags');
    if (process.platform === 'linux') {
      assert.ok(args.includes('--password-store=basic'), 'Linux uses matching cookie store for headless/headed handoff');
    }

    // While native sign-in window is open, headless CDP tools refuse with a clear message instead of clobbering the profile
    await assert.rejects(
      () => manager.snapshot('chat-google'),
      /native Google Chrome window is currently open/i,
    );

    await manager.close('chat-google');
    assert.equal(spawned[0].proc.killed, true, 'closing session terminates native sign-in process cleanly');
  } finally {
    await manager.close();
    try { rmSync(profileDir, { recursive: true, force: true }); } catch {}
  }
});

test('preparePersistentProfile clears stale SingletonLock and recovers from Chromium exit code 21', async () => {
  const { existsSync, symlinkSync } = await import('node:fs');
  const { hostname } = await import('node:os');
  const { EventEmitter } = await import('node:events');
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-lock-'));
  try {
    // 1. Stale SingletonLock pointing to a dead PID is cleared before launching Chromium
    symlinkSync(`${hostname()}-999999999`, join(dir, 'SingletonLock'));
    writeFileSync(join(dir, 'SingletonCookie'), 'stale');
    writeFileSync(join(dir, 'DevToolsActivePort'), '12345\n/devtools/browser/stale');
    const res = await preparePersistentProfile(dir);
    assert.equal(res.status, 'cleared-stale');
    assert.equal(existsSync(join(dir, 'SingletonLock')), false);
    assert.equal(existsSync(join(dir, 'SingletonCookie')), false);
    assert.equal(existsSync(join(dir, 'DevToolsActivePort')), false);

    // 2. If Chromium still exits with code 21 (RESULT_CODE_PROFILE_IN_USE) on the persistent profile,
    //    the manager falls back to a fresh temporary profile instead of failing with code 21.
    const seenDirs = [];
    const fakeSpawn = (_bin, args) => {
      const ud = args.find(a => a.startsWith('--user-data-dir='))?.slice('--user-data-dir='.length) ?? '';
      seenDirs.push(ud);
      const stderr = new EventEmitter();
      const proc = Object.assign(new EventEmitter(), {
        pid: 50000 + seenDirs.length,
        exitCode: null,
        stderr,
        kill() {
          this.exitCode = 0;
          queueMicrotask(() => this.emit('exit', 0));
        },
      });
      if (ud === dir) {
        queueMicrotask(() => {
          proc.exitCode = 21;
          proc.emit('exit', 21);
        });
      } else {
        // Trigger a recognizable non-21 exit so we don't need a real CDP socket, proving fallback ran with a temp dir!
        queueMicrotask(() => {
          stderr.emit('data', Buffer.from('mock fallback reached\n'));
          proc.exitCode = 42;
          proc.emit('exit', 42);
        });
      }
      return proc;
    };

    const mgr = createVisualBrowserManager({
      automationProfileDir: dir,
      findBrowserImpl: () => ({ found: true, name: 'Chromium', path: '/usr/bin/chromium' }),
      spawnImpl: fakeSpawn,
      sweepOnInit: false,
    });
    await assert.rejects(() => mgr.openInteractive('chat-code21'), /code 42.*mock fallback reached/);
    assert.ok(seenDirs.length >= 2, 'attempted persistent profile then fell back after code 21');
    assert.equal(seenDirs[0], dir);
    assert.notEqual(seenDirs.at(-1), dir, 'fallback used a separate temporary user-data-dir');
  } finally {
    try { rmSync(dir, { recursive: true, force: true }); } catch {}
  }
});

test('resolveBrowserStoragePaths relocates Snap Chromium profiles out of hidden $HOME dot-folders into ~/snap/chromium/common', () => {
  const snap = resolveBrowserStoragePaths('/snap/bin/chromium', '/home/alice/.strata/data/automation-browser-profile', {
    platform: 'linux',
    homeDir: '/home/alice',
    tempDir: '/tmp',
  });
  assert.equal(snap.isSnapChromium, true);
  assert.equal(snap.profileDir, '/home/alice/snap/chromium/common/polystrata-automation-profile');
  assert.equal(snap.tempBaseDir, '/home/alice/snap/chromium/common');

  // Non-Snap Google Chrome keeps the configured profile path untouched
  const chrome = resolveBrowserStoragePaths('/usr/bin/google-chrome', '/home/alice/.strata/data/automation-browser-profile', {
    platform: 'linux',
    homeDir: '/home/alice',
    tempDir: '/tmp',
  });
  assert.equal(chrome.isSnapChromium, false);
  assert.equal(chrome.profileDir, '/home/alice/.strata/data/automation-browser-profile');
  assert.equal(chrome.tempBaseDir, '/tmp');
});
