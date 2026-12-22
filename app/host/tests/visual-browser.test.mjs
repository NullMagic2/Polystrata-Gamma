import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createVisualBrowserManager, validateBrowserTarget, readDevToolsPortFile } from '../server/visual-browser.mjs';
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
