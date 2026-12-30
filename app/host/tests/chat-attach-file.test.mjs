import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';

const { code } = await transform(await readFile(new URL('../src/lib/chat-attach-file.ts', import.meta.url), 'utf8'), { loader: 'ts', format: 'esm' });
const { uploadChatFile, removeChatAttachment, FILE_ACCEPT } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

test('FILE_ACCEPT lists documents, CAT/design/archive formats, and text next to extensions (#3838)', () => {
  for (const t of ['image/*', 'application/pdf', 'text/*', '.pdf', '.md', '.docx', '.xlsx', '.pptx', '.sdlppx', '.psd', '.bin']) {
    assert.ok(FILE_ACCEPT.split(',').includes(t), t);
  }
});
test('non-text files (PDF, DOCX, SDLPPX, PSD, binaries) upload with asFile=1 and return name and path', async () => {
  let seen;
  const fake = async (url, init) => { seen = { url, init }; return { ok: true, json: async () => ({ files: [{ name: 'report-2.docx', path: '/tmp/.strata/attachments/report-2.docx', attached: true }] }) }; };
  const out = await uploadChatFile(new File(['PK\x03\x04'], 'report.docx', { type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' }), 's 1', fake);
  assert.equal(out.name, 'report-2.docx');
  assert.equal(out.path, '/tmp/.strata/attachments/report-2.docx');
  assert.match(seen.url, /\/api\/chat\/upload\?sessionId=s%201&name=report\.docx&asFile=1$/);
  assert.equal(seen.init.method, 'POST');
});
test('removing an uploaded attachment unstages it on the host', async () => {
  let seen;
  await removeChatAttachment('s1', '/tmp/a.psd', async (url, init) => { seen = { url, init }; return { ok: true }; });
  assert.match(seen.url, /\/api\/chat\/attachments$/);
  assert.deepEqual(JSON.parse(seen.init.body), { sessionId: 's1', path: '/tmp/a.psd', remove: true });
});
test('a refused upload says why', async () => {
  await assert.rejects(uploadChatFile(new File(['x'], 'a.pdf'), 's', async () => ({ ok: false, json: async () => ({ error: '"a.pdf" is bigger than 100 MB.' }) })), /bigger than 100 MB/);
});
