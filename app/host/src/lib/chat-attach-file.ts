/** Maximum size (100 MB) for non-vision file attachments (documents, archives, design files, binaries). */
export const MAX_ATTACH_FILE_BYTES = 100 * 1024 * 1024;

/** Any file that is not an inline text snippet or vision photo (PDF, DOCX, XLSX, PPTX, SDLPPX, PSD, archives, binaries, etc.)
 * is saved by the host in the chat's `.strata/attachments` folder and named in the next message (`@path`), so the assistant can inspect it (#3838). */
export async function uploadChatFile(file: File, sessionId: string, fetchFn: typeof fetch = fetch): Promise<{ name: string; path?: string }> {
  const host = (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';
  const res = await fetchFn(
    `${host}/api/chat/upload?sessionId=${encodeURIComponent(sessionId)}&name=${encodeURIComponent(file.name)}&asFile=1`,
    { method: 'POST', headers: { 'content-type': file.type || 'application/octet-stream' }, body: file },
  );
  const data = await res.json().catch(() => ({})) as { files?: { name: string; path?: string; attached?: boolean }[]; error?: string };
  if (!res.ok) throw new Error(data.error || 'The file could not be added. Try again.');
  const saved = data.files?.find(f => f.attached);
  return { name: saved?.name ?? file.name, ...(saved?.path ? { path: saved.path } : {}) };
}

/** Unstage a previously uploaded attachment when the user removes its chip before sending. */
export async function removeChatAttachment(sessionId: string, path: string, fetchFn: typeof fetch = fetch): Promise<void> {
  const host = (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';
  await fetchFn(`${host}/api/chat/attachments`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId, path, remove: true }),
  }).catch(() => undefined);
}

/** Known media/document types for callers that still reference an accept list; the composer file picker omits `accept` so any binary or custom extension can be chosen. */
export const FILE_ACCEPT = 'image/*,application/pdf,text/*,application/json,application/xml,application/zip,application/octet-stream,.pdf,.txt,.md,.markdown,.csv,.tsv,.ts,.tsx,.js,.jsx,.py,.json,.css,.rs,.go,.sh,.html,.htm,.yaml,.yml,.toml,.xml,.log,.doc,.docx,.xls,.xlsx,.ppt,.pptx,.odt,.ods,.odp,.rtf,.sdlppx,.sdlxliff,.xliff,.xlf,.tmx,.tbx,.psd,.psb,.ai,.eps,.zip,.7z,.tar,.gz,.rar,.bin';
