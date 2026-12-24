/**
 * In-RAM RAG Context Archive & Zero-LLM Compaction for PolyStrata-Gamma.
 *
 * Replaces slow, GPU-blocking LLM summarization during compaction with:
 *   1. Instant (<15 ms on CPU) archiving of evicted turns & tool outputs into an
 *      in-RAM SQLite (`:memory:`) hybrid FTS5 BM25 + 256-dim Int8 vector store.
 *   2. A compact, deterministic state ledger (user goals, active todo checklist,
 *      touched files, shell/browser outcomes, unresolved errors, large-output stubs)
 *      plus top-K relevant verbatim excerpts retrieved via RRF — freeing 75–95% of
 *      the compacted region with zero GPU calls.
 *   3. Lossless on-demand recall via the read-only `context_recall` Harness tool.
 */
import { DatabaseSync } from 'node:sqlite';
import { cosineInt8, embedTextInt8 } from '../cognitive-memory.mjs';
import { CHARS_PER_TOKEN, estimateMessage } from './context-budget.mjs';

const CHUNK_CHARS = 1800;
const MIN_ARCHIVE_SOURCE_TOKENS = 480;
const MAX_CHECKPOINT_CHARS = 6400; // ~1,600 tokens hard ceiling so active window stays ultra-fast
const MAX_RECALL_CHARS = 6000;     // stays below Harness 8 KB tool pruner
export const DEFAULT_MAX_ACTIVE_TOKENS = 24_000; // cap active prompt in fast short-context regime (never 100K!)
export const MIN_ACTIVE_TOKENS = 8_192;
export const MAX_ACTIVE_TOKENS = 131_072;
const DEFAULT_RETAIN_TAIL_TOKENS = 3_600; // compact recent tail after rollover (~1-3 exchanges)
const LIVE_OVERSIZED_TOOL_CHARS = 18_000; // >4.5K-token single tool dump offloaded to RAM immediately on arrival
const ROLLOVER_TOOL_STUB_CHARS = 3_600;   // older tool dumps in retained tail stubbed at epoch rollover
const RRF_K = 60;
const DEFAULT_MAX_RAM_BYTES = 256 * 1024 * 1024; // 256 MiB across active chats
const RAM_RAG_MARKER = '[RAM-RAG Archive Checkpoint';

export function resolveActiveBudget(contextWindow = 0, env = process.env, configuredMaxTokens = null) {
  if (configuredMaxTokens === 0) return Number.POSITIVE_INFINITY;
  let configured = null;
  if (Number.isInteger(configuredMaxTokens) && configuredMaxTokens >= MIN_ACTIVE_TOKENS) {
    configured = Math.min(MAX_ACTIVE_TOKENS, configuredMaxTokens);
  } else {
    const raw = Number.parseInt(String(env?.STRATA_RAM_RAG_MAX_ACTIVE_TOKENS ?? ''), 10);
    if (raw === 0) return Number.POSITIVE_INFINITY;
    configured = Number.isFinite(raw) && raw >= MIN_ACTIVE_TOKENS ? Math.min(MAX_ACTIVE_TOKENS, raw) : DEFAULT_MAX_ACTIVE_TOKENS;
  }
  if (Number.isFinite(contextWindow) && contextWindow > 0) {
    return Math.max(MIN_ACTIVE_TOKENS, Math.min(configured, Math.floor(contextWindow * 0.65)));
  }
  return configured;
}

function balancedBoundaries(messages) {
  const ok = new Array(messages.length + 1).fill(false);
  let open = 0;
  for (let i = 0; i < messages.length; i++) {
    ok[i] = open <= 0;
    const m = messages[i];
    if (m?.role === 'assistant' && Array.isArray(m.content)) {
      open += m.content.filter(b => b?.type === 'tool-call').length;
    } else if (m?.role === 'tool') {
      open = Math.max(0, open - 1);
    }
  }
  ok[messages.length] = open <= 0;
  return ok;
}

function messageKey(m, fallbackIndex) {
  if (typeof m?.id === 'string' && m.id) return `id:${m.id}`;
  if (typeof m?.toolCallId === 'string' && m.toolCallId) return `tc:${m.toolCallId}`;
  if (typeof m?.source?.callId === 'string' && m.source.callId) return `sc:${m.source.callId}`;
  if (typeof m?.source?.rpcId === 'string' && m.source.rpcId) return `rpc:${m.source.rpcId}`;
  return `idx:${fallbackIndex}`;
}

function clip(text, max) {
  const s = String(text ?? '').replace(/\s+/g, ' ').trim();
  return s.length > max ? s.slice(0, Math.max(0, max - 1)) + '…' : s;
}

function clipMultiline(text, max) {
  const s = String(text ?? '').trim();
  return s.length > max ? s.slice(0, Math.max(0, max - 1)) + '…' : s;
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function queryTerms(query) {
  const raw = String(query ?? '')
    .toLowerCase()
    .match(/[\p{L}\p{N}_]{2,}/gu) ?? [];
  const unique = [...new Set(raw.map(t => t.replace(/[^a-z0-9_\u00c0-\u024f]/gi, '')).filter(t => t.length >= 2))];
  const long = unique.filter(t => t.length >= 3);
  return (long.length ? long : unique).slice(0, 14);
}

function toFtsQuery(query) {
  const terms = queryTerms(query);
  if (!terms.length) return '';
  return terms.map(t => `"${t}"*`).join(' OR ');
}

function parseCallArgs(argumentsJson) {
  try {
    const parsed = JSON.parse(argumentsJson);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function callTargetHint(name, args) {
  const raw = args.file_path ?? args.path ?? args.url ?? args.query ?? args.pattern ?? args.command ?? args.description ?? '';
  if (typeof raw === 'string' && raw.trim()) return clip(raw, 96);
  if (name === 'todo_write' && Array.isArray(args.todos)) return `${args.todos.length} todo item(s)`;
  return '';
}

function splitTextChunks(text, maxChars = CHUNK_CHARS) {
  const s = String(text ?? '');
  if (!s.trim()) return [];
  if (s.length <= maxChars) return [s];
  const out = [];
  for (let from = 0; from < s.length;) {
    let to = Math.min(from + maxChars, s.length);
    if (to < s.length) {
      const nl = s.lastIndexOf('\n', to - 1);
      if (nl >= from + Math.floor(maxChars * 0.5)) to = nl + 1;
      else if (/[\uD800-\uDBFF]/.test(s[to - 1])) to--;
    }
    const piece = s.slice(from, to);
    if (piece.trim()) out.push(piece);
    from = to;
  }
  return out;
}

const MEDIA_BLOCK_RE = /^(?:image|image_url|input_image|audio|input_audio|video|video_url|file|document)$/i;
const MEDIA_PATH_RE = /(?:^|[\s"'`(])((?:\/|\.{1,2}\/|[A-Za-z]:\\)?[^\s"'`()<>[\]{},;]+?\.(?:mp4|mkv|mov|webm|avi|m4v|mp3|wav|m4a|flac|ogg|opus|aac|png|jpe?g|webp|gif|bmp|pdf))(?=$|[\s"'`),.;:])/giu;

function mediaPointerFromBlock(block) {
  if (!block || typeof block !== 'object') return null;
  const rawType = String(block.type ?? '');
  if (!MEDIA_BLOCK_RE.test(rawType)) return null;
  const kind = /video/i.test(rawType) ? 'video' : /audio/i.test(rawType) ? 'audio' : /image/i.test(rawType) ? 'image' : 'file';
  const ref = block.path ?? block.file_path ?? block.filePath
    ?? block.attachment?.path ?? block.attachment?.filePath ?? block.attachment?.name ?? block.attachment?.id
    ?? block.filename ?? block.name
    ?? (typeof block.url === 'string' && !block.url.startsWith('data:') ? block.url : null)
    ?? (typeof block.image_url?.url === 'string' && !block.image_url.url.startsWith('data:') ? block.image_url.url : null)
    ?? (typeof block.video_url?.url === 'string' && !block.video_url.url.startsWith('data:') ? block.video_url.url : null)
    ?? block.id ?? '(inline attachment)';
  const mime = block.mimeType ?? block.mime_type ?? block.attachment?.mimeType ?? '';
  const safeRef = clip(String(ref), 160);
  return {
    kind,
    ref: safeRef,
    mime: mime ? clip(String(mime), 48) : '',
    text: `[media pointer (${kind}${mime ? `, ${clip(String(mime), 48)}` : ''}): ${safeRef}]`,
  };
}

function extractMediaPathsFromText(text) {
  const found = [];
  const sample = String(text ?? '').slice(0, 8000);
  for (const m of sample.matchAll(MEDIA_PATH_RE)) {
    const p = m[1];
    if (!p || p.startsWith('data:')) continue;
    const ext = p.slice(p.lastIndexOf('.') + 1).toLowerCase();
    const kind = /^(?:mp4|mkv|mov|webm|avi|m4v)$/.test(ext) ? 'video'
      : /^(?:mp3|wav|m4a|flac|ogg|opus|aac)$/.test(ext) ? 'audio'
        : /^(?:png|jpe?g|webp|gif|bmp)$/.test(ext) ? 'image' : 'file';
    found.push({ kind, ref: clip(p, 160) });
    if (found.length >= 6) break;
  }
  return found;
}

function isErrorText(text, message) {
  if (message?.isError === true) return true;
  return /(?:^|\n)\s*(?:error|exception|traceback|failed|fatal|enoent|econnrefused|typeerror|syntaxerror|assertionerror)\b/i.test(String(text ?? '').slice(0, 1200));
}

function humanUserText(message) {
  if (message?.role !== 'user' || (message.source?.kind && message.source.kind !== 'user')) return '';
  const text = (Array.isArray(message.content) ? message.content : [])
    .filter(b => b?.type === 'text' && typeof b.text === 'string')
    .map(b => b.text.trim())
    .filter(Boolean)
    .join('\n')
    .trim();
  if (!text || text.includes(RAM_RAG_MARKER)) return '';
  if (text.startsWith('Attached image(s) from tool result:') || text.startsWith('Tool screenshot:')) return '';
  return text;
}

function extractBody(messages) {
  if (!Array.isArray(messages) || messages.length < 2) return [];
  const start = messages[0]?.role === 'system' ? 1 : 0;
  // The last message of a compaction request is the Harness's compaction instruction.
  return messages.slice(start, -1);
}

/** Create an in-RAM SQLite FTS5 + Int8 vector archive for zero-LLM context compaction. */
export function createRamRagContextStore({ maxBytes = DEFAULT_MAX_RAM_BYTES } = {}) {
  const db = new DatabaseSync(':memory:');
  db.exec(`
    CREATE TABLE chunks (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id TEXT NOT NULL,
      compaction_gen INTEGER NOT NULL,
      seq INTEGER NOT NULL,
      role TEXT NOT NULL,
      tool_name TEXT NOT NULL DEFAULT '',
      target TEXT NOT NULL DEFAULT '',
      title TEXT NOT NULL,
      content TEXT NOT NULL,
      byte_len INTEGER NOT NULL,
      embedding BLOB NOT NULL,
      created_at INTEGER NOT NULL
    );
    CREATE INDEX idx_chunks_session ON chunks(session_id, compaction_gen, seq);
    CREATE VIRTUAL TABLE chunks_fts USING fts5(
      title,
      target,
      content,
      content='chunks',
      content_rowid='id',
      tokenize='unicode61'
    );
    CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
      INSERT INTO chunks_fts(rowid, title, target, content) VALUES (new.id, new.title, new.target, new.content);
    END;
    CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
      INSERT INTO chunks_fts(chunks_fts, rowid, title, target, content) VALUES('delete', old.id, old.title, old.target, old.content);
    END;
  `);

  const insertStmt = db.prepare(`
    INSERT INTO chunks (session_id, compaction_gen, seq, role, tool_name, target, title, content, byte_len, embedding, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);
  const getChunkStmt = db.prepare(`
    SELECT id, session_id, compaction_gen, seq, role, tool_name, target, title, content, byte_len, created_at
    FROM chunks WHERE session_id = ? AND id = ?
  `);
  const sessionChunksStmt = db.prepare(`
    SELECT id, compaction_gen, seq, role, tool_name, target, title, content, byte_len, embedding, created_at
    FROM chunks WHERE session_id = ? ORDER BY id DESC LIMIT ?
  `);
  const ftsStmt = db.prepare(`
    SELECT c.id, bm25(chunks_fts) AS rank
    FROM chunks_fts
    JOIN chunks c ON c.id = chunks_fts.rowid
    WHERE c.session_id = ? AND chunks_fts MATCH ?
    ORDER BY rank ASC
    LIMIT ?
  `);
  const deleteSessionStmt = db.prepare('DELETE FROM chunks WHERE session_id = ?');

  /** @type {Map<string, { gen: number, chunks: number, bytes: number, lastAccess: number, goals: string[], latestUserRequest: string }>} */
  const meta = new Map();
  /** @type {Map<string, { cutKey: string, cutIndex: number, checkpointMsg: object, stubbedTools: Map<string, object>, archivedTokens: number }>} */
  const epochs = new Map();
  let totalBytes = 0;

  function ensureMeta(sessionId) {
    const sid = String(sessionId || 'default');
    let entry = meta.get(sid);
    if (!entry) {
      entry = { gen: 0, chunks: 0, bytes: 0, lastAccess: Date.now(), goals: [], latestUserRequest: '' };
      meta.set(sid, entry);
    }
    entry.lastAccess = Date.now();
    return { sid, entry };
  }

  function evictIfNeeded(keepSessionId) {
    if (totalBytes <= maxBytes) return;
    const candidates = [...meta.entries()]
      .filter(([sid]) => sid !== keepSessionId)
      .sort((a, b) => a[1].lastAccess - b[1].lastAccess);
    for (const [sid, info] of candidates) {
      if (totalBytes <= maxBytes) break;
      deleteSessionStmt.run(sid);
      totalBytes = Math.max(0, totalBytes - info.bytes);
      meta.delete(sid);
    }
  }

  function hasArchive(sessionId) {
    if (!sessionId) return false;
    const entry = meta.get(String(sessionId));
    return Boolean(entry && entry.chunks > 0);
  }

  function stats(sessionId) {
    const entry = meta.get(String(sessionId));
    return entry ? { ...entry, totalRamBytes: totalBytes } : null;
  }

  function clearSession(sessionId) {
    const sid = String(sessionId || '');
    const entry = meta.get(sid);
    epochs.delete(sid);
    if (!entry) return;
    deleteSessionStmt.run(sid);
    totalBytes = Math.max(0, totalBytes - entry.bytes);
    meta.delete(sid);
  }

  function clearActiveEpoch(sessionId) {
    if (!sessionId) return;
    epochs.delete(String(sessionId));
  }

  function activeSavingsTokens(sessionId) {
    if (!sessionId) return 0;
    return epochs.get(String(sessionId))?.archivedTokens ?? 0;
  }

  function searchChunks(sessionId, query, limit = 5) {
    const sid = String(sessionId || '');
    if (!hasArchive(sid)) return [];
    const entry = meta.get(sid);
    entry.lastAccess = Date.now();
    const maxN = Math.max(1, Math.min(12, Number(limit) || 5));
    const q = String(query ?? '').trim();
    const allRows = sessionChunksStmt.all(sid, 800);
    if (!allRows.length) return [];

    if (!q) {
      return allRows.slice(0, maxN).map(r => ({ ...r, score: 1 }));
    }

    const ftsRanks = new Map();
    const ftsQuery = toFtsQuery(q);
    if (ftsQuery) {
      try {
        const hits = ftsStmt.all(sid, ftsQuery, Math.max(24, maxN * 4));
        hits.forEach((row, idx) => ftsRanks.set(row.id, idx + 1));
      } catch { /* ignore malformed FTS syntax */ }
    }

    const qVec = embedTextInt8(q);
    const vecScored = allRows.map(row => {
      const emb = new Int8Array(row.embedding.buffer, row.embedding.byteOffset, row.embedding.byteLength);
      return { id: row.id, sim: cosineInt8(qVec, emb) };
    }).sort((a, b) => b.sim - a.sim);
    const vecRanks = new Map();
    vecScored.forEach((item, idx) => {
      if (item.sim > 0.05) vecRanks.set(item.id, idx + 1);
    });

    const terms = queryTerms(q);
    const termFreq = new Map();
    const rowTermHits = new Map();
    if (terms.length) {
      for (const row of allRows) {
        const hay = `${row.title} ${row.target} ${row.content}`.toLowerCase();
        const matched = [];
        for (const t of terms) {
          if (hay.includes(t)) {
            matched.push(t);
            termFreq.set(t, (termFreq.get(t) ?? 0) + 1);
          }
        }
        if (matched.length) rowTermHits.set(row.id, matched);
      }
    }

    const byId = new Map(allRows.map(r => [r.id, r]));
    const total = allRows.length;
    const scored = [];
    for (let idx = 0; idx < allRows.length; idx++) {
      const row = allRows[idx];
      const fRank = ftsRanks.get(row.id);
      const vRank = vecRanks.get(row.id);
      const matched = rowTermHits.get(row.id) ?? [];
      if (!fRank && !vRank && !matched.length) continue;
      let score = 0;
      if (fRank) score += 1.0 / (RRF_K + fRank);
      if (vRank) score += 0.9 / (RRF_K + vRank);
      if (matched.length) {
        // Exact term-coverage + IDF boost ensures chunks matching distinctive identifiers
        // (e.g. "tax_total" + "115") always outrank tiny stubs matching a single common word.
        let idfSum = 0;
        for (const t of matched) idfSum += Math.log(1 + total / (1 + (termFreq.get(t) ?? 1)));
        const coverage = matched.length / terms.length;
        score += coverage * 0.12 + idfSum * 0.025;
      }
      if (row.role === 'tool' || row.role === 'assistant') score += 0.008;
      const recency = (total - idx) / Math.max(1, total);
      scored.push({ ...row, score: score + recency * 0.002 });
    }
    scored.sort((a, b) => b.score - a.score || b.id - a.id);
    if (scored.length) return scored.slice(0, maxN);
    // Fallback to highest vector similarity if query had no strong FTS match
    return vecScored.slice(0, maxN).map(v => ({ ...byId.get(v.id), score: v.sim })).filter(Boolean);
  }

  /**
   * Archive the compacted conversation slice into RAM and return a compact deterministic
   * checkpoint (zero LLM calls). Returns `{ reason }` if the slice is too small so tiny
   * synthetic/edge inputs can fall back cleanly.
   */
  function compactToRamRag(sessionId, options = {}) {
    const messages = options.messages ?? [];
    const body = extractBody(messages);
    if (body.length < 2) return { reason: 'insufficient-history' };

    const sourceTokens = body.reduce((sum, m) => sum + estimateMessage(m), 0);
    if (sourceTokens < MIN_ARCHIVE_SOURCE_TOKENS) return { reason: 'too-small' };

    const { sid, entry } = ensureMeta(sessionId);
    const gen = entry.gen + 1;
    const now = Date.now();

    const calls = new Map();
    const userRequests = [];
    const fileOps = new Map();     // key -> { tool, target, status, chunkId }
    const actionLog = [];          // { tool, target, status, chunkId }
    const errors = [];             // { source, snippet, chunkId }
    const largeOutputs = [];       // { chunkId, role, tool, target, bytes, title }
    const mediaPointers = new Map(); // ref -> { kind, ref, chunkId }
    let latestTodos = null;
    const inserted = [];
    let seq = 0;
    let addedBytes = 0;

    const noteMedia = (kind, ref, chunkId) => {
      if (!ref || ref === '(inline attachment)' && mediaPointers.size >= 12) return;
      const key = `${kind}:${ref}`;
      if (!mediaPointers.has(key)) mediaPointers.set(key, { kind, ref, chunkId });
    };

    const addChunk = ({ role, toolName = '', target = '', title, content }) => {
      const text = String(content ?? '').trim();
      if (!text) return null;
      const pieces = splitTextChunks(text, CHUNK_CHARS);
      let firstId = null;
      for (let p = 0; p < pieces.length; p++) {
        const piece = pieces[p];
        const partTitle = pieces.length > 1 ? `${title} (part ${p + 1}/${pieces.length})` : title;
        const emb = embedTextInt8(`${partTitle} ${target} ${piece.slice(0, 1200)}`);
        const byteLen = Buffer.byteLength(piece, 'utf8');
        const info = insertStmt.run(
          sid, gen, ++seq, role, toolName, target, partTitle, piece, byteLen,
          Buffer.from(emb.buffer, emb.byteOffset, emb.byteLength), now,
        );
        const id = Number(info.lastInsertRowid);
        if (firstId === null) firstId = id;
        inserted.push({ id, role, toolName, target, title: partTitle, content: piece, byteLen });
        addedBytes += byteLen;
      }
      return firstId;
    };

    db.exec('BEGIN');
    try {
      for (const message of body) {
        if (!message || !['user', 'developer', 'assistant', 'tool'].includes(message.role)) continue;
        const blocks = Array.isArray(message.content)
          ? message.content
          : (typeof message.content === 'string' ? [{ type: 'text', text: message.content }] : []);

        for (const block of blocks) {
          if (!block) continue;
          if (block.type === 'reasoning' && message.role === 'assistant') continue;
          if (message.role === 'developer' && ['tool-addition', 'tool-removal'].includes(block.type)) continue;

          if (block.type === 'tool-call' && message.role === 'assistant') {
            const args = parseCallArgs(block.arguments);
            const target = callTargetHint(block.name, args);
            calls.set(block.id, { name: block.name, target, args });
            if (block.name === 'todo_write' && Array.isArray(args.todos)) {
              latestTodos = args.todos;
            }
            const title = `tool call: ${block.name}${target ? ` (${target})` : ''}`;
            const cid = addChunk({
              role: 'tool-call',
              toolName: block.name,
              target,
              title,
              content: typeof block.arguments === 'string' ? block.arguments : JSON.stringify(args),
            });
            if (cid && ['edit', 'write', 'read'].includes(block.name) && target) {
              fileOps.set(`${block.name}:${target}`, { tool: block.name, target, status: 'called', chunkId: cid });
            }
            continue;
          }

          if (block.type !== 'text' || typeof block.text !== 'string') {
            // Text-only RAG: never store binary/base64 media blobs; archive only lightweight file/URL pointers.
            const ptr = mediaPointerFromBlock(block);
            if (ptr) {
              const cid = addChunk({
                role: message.role === 'user' ? 'user' : message.role,
                target: ptr.ref,
                title: `${ptr.kind} pointer: ${clip(ptr.ref, 72)}`,
                content: ptr.text,
              });
              if (cid) noteMedia(ptr.kind, ptr.ref, cid);
            }
            continue;
          }
          const text = block.text.trim();
          if (!text) continue;

          // Do not re-archive our own previous RAM-RAG checkpoint wrapper verbatim.
          if (text.includes(RAM_RAG_MARKER)) continue;

          if (message.role === 'user') {
            const isHuman = Boolean(humanUserText(message));
            const title = isHuman ? `user: ${clip(text, 72)}` : `note (${message.source?.kind ?? 'synthetic'}): ${clip(text, 64)}`;
            const cid = addChunk({ role: isHuman ? 'user' : 'note', title, content: text });
            if (isHuman && cid) {
              userRequests.push({ text, chunkId: cid });
              for (const mp of extractMediaPathsFromText(text)) noteMedia(mp.kind, mp.ref, cid);
            }
          } else if (message.role === 'assistant') {
            const cid = addChunk({ role: 'assistant', title: `assistant: ${clip(text, 72)}`, content: text });
            if (cid) {
              for (const mp of extractMediaPathsFromText(text)) noteMedia(mp.kind, mp.ref, cid);
              if (Buffer.byteLength(text, 'utf8') >= 2048) {
                largeOutputs.push({ chunkId: cid, role: 'assistant', tool: '', target: clip(text, 64), bytes: Buffer.byteLength(text, 'utf8') });
              }
            }
          } else if (message.role === 'tool') {
            const callId = message.source?.callId ?? message.toolCallId;
            const call = calls.get(callId);
            const toolName = call?.name ?? 'tool';
            const target = call?.target ?? '';
            const failed = isErrorText(text, message);
            const title = `tool result: ${toolName}${target ? ` (${target})` : ''}${failed ? ' [error]' : ''}`;
            const cid = addChunk({ role: 'tool', toolName, target, title, content: text });
            if (cid) {
              const bytes = Buffer.byteLength(text, 'utf8');
              for (const mp of extractMediaPathsFromText(`${target} ${text.slice(0, 4000)}`)) noteMedia(mp.kind, mp.ref, cid);
              if (['edit', 'write', 'read'].includes(toolName) && target) {
                fileOps.set(`${toolName}:${target}`, { tool: toolName, target, status: failed ? 'error' : 'ok', chunkId: cid });
              } else if (toolName !== 'context_recall' && toolName !== 'todo_write') {
                actionLog.push({ tool: toolName, target, status: failed ? 'error' : 'ok', chunkId: cid });
              }
              if (failed) {
                errors.push({ source: `${toolName}${target ? ` (${target})` : ''}`, snippet: clip(text, 180), chunkId: cid });
              }
              if (bytes >= 1536) {
                largeOutputs.push({ chunkId: cid, role: 'tool', tool: toolName, target: target || clip(text, 64), bytes });
              }
            }
          } else if (message.role === 'developer') {
            addChunk({ role: 'developer', title: `developer: ${clip(text, 72)}`, content: text });
          }
        }
      }
      db.exec('COMMIT');
    } catch (err) {
      try { db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }

    if (!inserted.length) return { reason: 'no-archivable-content' };

    entry.gen = gen;
    entry.chunks += inserted.length;
    entry.bytes += addedBytes;
    totalBytes += addedBytes;
    if (userRequests.length && !entry.goals.length) {
      entry.goals.push(clip(userRequests[0].text, 420));
    }
    const explicitCurrentRequest = typeof options.currentUserRequest === 'string' ? options.currentUserRequest.trim() : '';
    const latestFromSlice = userRequests.length ? userRequests.at(-1).text.trim() : '';
    const activeUserRequest = clip(explicitCurrentRequest || latestFromSlice || entry.latestUserRequest || entry.goals[0] || '', 900);
    if (explicitCurrentRequest) {
      entry.latestUserRequest = clip(explicitCurrentRequest, 900);
    } else if (latestFromSlice) {
      entry.latestUserRequest = clip(latestFromSlice, 900);
    }
    evictIfNeeded(sid);

    const sourceChars = sourceTokens * CHARS_PER_TOKEN;
    const maxChars = Math.min(
      MAX_CHECKPOINT_CHARS,
      Math.max(1200, Math.floor((options.maxTokens ?? 4096) * CHARS_PER_TOKEN * 0.6)),
      Math.floor(sourceChars * 0.45),
    );

    // Build the compact deterministic checkpoint under `maxChars`.
    const lines = [
      `${RAM_RAG_MARKER} · gen ${gen} · +${inserted.length} chunks (${formatBytes(addedBytes)}) archived; ${entry.chunks} total (${formatBytes(entry.bytes)}) in RAM]`,
      'Earlier turns and bulky tool outputs are archived verbatim in RAM to keep context short and fast.',
      'Do NOT repeat completed work. Call `context_recall` with a `query` or `chunk_id` (e.g. `{"chunk_id": 14}`) whenever you need exact earlier code, logs, URLs, or tool outputs.',
    ];

    const appendWithin = (sectionTitle, items) => {
      if (!items.length) return;
      const head = `\n### ${sectionTitle}`;
      if (lines.join('\n').length + head.length + 24 > maxChars) return;
      const added = [head];
      let curLen = lines.join('\n').length + head.length;
      for (const item of items) {
        const line = `- ${item}`;
        if (curLen + line.length + 1 > maxChars) break;
        added.push(line);
        curLen += line.length + 1;
      }
      if (added.length > 1) lines.push(...added);
    };

    // 1. Current Active User Request FIRST (never bury it behind an older completed turn!)
    if (activeUserRequest) {
      appendWithin('Current User Request (answer THIS request)', [
        `${activeUserRequest}`,
      ]);
    }
    const priorUserLines = [];
    for (const u of userRequests.slice(-3)) {
      const text = clip(u.text, 320);
      if (activeUserRequest && text.slice(0, 80) === activeUserRequest.slice(0, 80)) continue;
      priorUserLines.push(`[#c${u.chunkId}] ${text}`);
    }
    if (priorUserLines.length) {
      appendWithin('Earlier Completed User Requests (historical context only)', priorUserLines);
    }

    // 2. Active Checklist
    if (Array.isArray(latestTodos) && latestTodos.length) {
      const todoLines = latestTodos.slice(0, 10).map(t => `[${t.status || 'pending'}] ${clip(t.content ?? t.text ?? '', 140)}`);
      appendWithin('Checklist State', todoLines);
    }

    // 3. Touched Files
    if (fileOps.size) {
      const fileLines = [...fileOps.values()].slice(-14).map(f => `${f.tool} \`${f.target}\` (${f.status}) [#c${f.chunkId}]`);
      appendWithin('Touched Files', fileLines);
    }

    // 3b. Media & Binary File Pointers (text-only pointers to video/audio/image/pdf files)
    if (mediaPointers.size) {
      const mediaLines = [...mediaPointers.values()].slice(-10).map(m => `${m.kind}: \`${m.ref}\` [#c${m.chunkId}]`);
      appendWithin('Media File Pointers', mediaLines);
    }

    // 4. Recent Tool / Browser / Shell Outcomes
    if (actionLog.length) {
      const seenActions = new Set();
      const actLines = [];
      for (let i = actionLog.length - 1; i >= 0 && actLines.length < 10; i--) {
        const a = actionLog[i];
        const key = `${a.tool}:${a.target}:${a.status}`;
        if (seenActions.has(key)) continue;
        seenActions.add(key);
        actLines.unshift(`${a.tool}${a.target ? ` \`${a.target}\`` : ''} -> ${a.status} [#c${a.chunkId}]`);
      }
      appendWithin('Recent Tool Outcomes', actLines);
    }

    // 5. Unresolved Errors / Dead Ends
    if (errors.length) {
      appendWithin('Errors Observed', errors.slice(-4).map(e => `${e.source}: ${e.snippet} [#c${e.chunkId}]`));
    }

    // 6. Top-K Relevant Archived Excerpts (FTS5 + Int8 vector RRF against latest user focus)
    const focusText = [
      activeUserRequest || '',
      ...(Array.isArray(latestTodos) ? latestTodos.filter(t => t.status !== 'completed').map(t => t.content ?? '') : []),
    ].join(' ').trim();
    if (focusText) {
      const hits = searchChunks(sid, focusText, 4);
      const excerptLines = hits
        .filter(h => h.role !== 'user') // user goals already included above
        .slice(0, 3)
        .map(h => `[#c${h.id} ${h.title}] ${clipMultiline(h.content, 420)}`);
      appendWithin('Relevant Archived Excerpts', excerptLines);
    }

    // 7. Offloaded Large Tool Outputs Pointer Index
    if (largeOutputs.length) {
      const sorted = largeOutputs
        .slice()
        .sort((a, b) => b.bytes - a.bytes)
        .slice(0, 8)
        .map(o => `#c${o.chunkId} ${o.tool || o.role}${o.target ? ` (${o.target})` : ''} · ${formatBytes(o.bytes)}`);
      appendWithin('Offloaded Large Outputs (fetch via context_recall)', sorted);
    }

    const text = lines.join('\n');
    const outputTokens = Math.ceil(text.length / CHARS_PER_TOKEN) + 32;
    if (outputTokens >= Math.floor(sourceTokens * 0.7)) {
      return { reason: 'not-smaller' };
    }

    return {
      text,
      sourceBytes: addedBytes,
      outputBytes: Buffer.byteLength(text, 'utf8'),
      sourceTokens,
      outputTokens,
      archivedChunks: inserted.length,
      totalChunks: entry.chunks,
      totalArchivedBytes: entry.bytes,
      gen,
    };
  }

  function archiveSingleToolMessage(sid, message, callMeta, maxKeepHead, maxKeepTail) {
    const blocks = Array.isArray(message?.content) ? message.content : [];
    let changed = false;
    const { entry } = ensureMeta(sid);
    const now = Date.now();
    const newBlocks = [];
    for (const block of blocks) {
      if (block?.type !== 'text' || typeof block.text !== 'string') {
        const ptr = mediaPointerFromBlock(block);
        if (ptr && maxKeepHead === 0) {
          changed = true;
          newBlocks.push({ type: 'text', text: ptr.text });
          continue;
        }
        newBlocks.push(block);
        continue;
      }
      const text = block.text;
      const threshold = maxKeepHead > 0 ? LIVE_OVERSIZED_TOOL_CHARS : ROLLOVER_TOOL_STUB_CHARS;
      if (text.length <= threshold || text.includes('[archived to RAM-RAG')) {
        newBlocks.push(block);
        continue;
      }
      const pieces = splitTextChunks(text, CHUNK_CHARS);
      if (!pieces.length) {
        newBlocks.push(block);
        continue;
      }
      const toolName = callMeta?.name ?? 'tool';
      const target = callMeta?.target ?? '';
      let firstId = null;
      let lastId = null;
      let addedBytes = 0;
      db.exec('BEGIN');
      try {
        for (let p = 0; p < pieces.length; p++) {
          const piece = pieces[p];
          const title = `tool result: ${toolName}${target ? ` (${target})` : ''}${pieces.length > 1 ? ` (part ${p + 1}/${pieces.length})` : ''}`;
          const emb = embedTextInt8(`${title} ${target} ${piece.slice(0, 1200)}`);
          const byteLen = Buffer.byteLength(piece, 'utf8');
          const info = insertStmt.run(
            sid, entry.gen, p + 1, 'tool', toolName, target, title, piece, byteLen,
            Buffer.from(emb.buffer, emb.byteOffset, emb.byteLength), now,
          );
          const id = Number(info.lastInsertRowid);
          if (firstId === null) firstId = id;
          lastId = id;
          addedBytes += byteLen;
        }
        db.exec('COMMIT');
      } catch (err) {
        try { db.exec('ROLLBACK'); } catch { /* ignore */ }
        throw err;
      }
      entry.chunks += pieces.length;
      entry.bytes += addedBytes;
      totalBytes += addedBytes;
      evictIfNeeded(sid);

      const rangeRef = firstId === lastId ? `#c${firstId}` : `#c${firstId}..#c${lastId}`;
      const header = `[archived to RAM-RAG ${rangeRef} · ${toolName}${target ? ` (${target})` : ''} · ${formatBytes(addedBytes)} — call context_recall({"chunk_id": ${firstId}}) or context_recall({"query": "..."}) for exact lines]`;
      let stubText = header;
      if (maxKeepHead > 0) {
        const head = text.slice(0, maxKeepHead).trimEnd();
        const tail = maxKeepTail > 0 ? text.slice(text.length - maxKeepTail).trimStart() : '';
        stubText = `${header}\n\n${head}\n\n[… middle omitted; archived in RAM-RAG ${rangeRef} …]\n\n${tail}`;
      }
      newBlocks.push({ type: 'text', text: stubText });
      changed = true;
    }
    return changed ? { ...message, content: newBlocks } : message;
  }

  /**
   * Enforce a fast, KV-cache-preserving active working window directly on outgoing
   * agent requests so local models NEVER stall reading 50K–100K+ tokens at once.
   *
   * - Between rollovers: replays the EXACT same pinned checkpoint + tail (99%+ KV reuse).
   * - When active tokens exceed `maxActiveTokens` (default 24K): archives everything
   *   before the last ~3.6K tokens into RAM-RAG in <15 ms (0 LLM calls) and pins a
   *   compact ~1.2K-token deterministic checkpoint.
   * - Single giant tool dumps (>18 KB) are archived on arrival with a head+tail preview
   *   and cached per toolCallId so subsequent turns remain byte-identical.
   */
  function projectActiveWindow(sessionId, options = {}) {
    const messages = options?.messages;
    if (!Array.isArray(messages) || messages.length < 3 || options?.purpose !== undefined) {
      return { messages, changed: false, rolledOver: false };
    }
    const sid = String(sessionId || 'default');
    let sysEnd = 0;
    while (sysEnd < messages.length && messages[sysEnd]?.role === 'system') sysEnd++;
    const systemMsgs = messages.slice(0, sysEnd);
    const body = messages.slice(sysEnd);
    if (body.length < 2) return { messages, changed: false, rolledOver: false };

    const maxActiveTokens = resolveActiveBudget(options.contextWindow ?? 0, process.env, options.maxActiveTokens ?? null);
    if (!Number.isFinite(maxActiveTokens)) return { messages, changed: false, rolledOver: false };
    const toolTokens = Number(options.toolTokens) || 0;
    const sysTokens = systemMsgs.reduce((s, m) => s + estimateMessage(m), 0);

    // Map tool call metadata for clean stub titles
    const callMap = new Map();
    for (const m of body) {
      if (m?.role === 'assistant' && Array.isArray(m.content)) {
        for (const b of m.content) {
          if (b?.type === 'tool-call' && typeof b.id === 'string') {
            const args = parseCallArgs(b.arguments);
            callMap.set(b.id, { name: b.name, target: callTargetHint(b.name, args) });
          }
        }
      }
    }

    let epoch = epochs.get(sid) ?? null;
    let tailStart = 0;
    if (epoch) {
      let foundIdx = -1;
      for (let i = 0; i < body.length; i++) {
        if (messageKey(body[i], i) === epoch.cutKey) { foundIdx = i; break; }
      }
      if (foundIdx > 0 && foundIdx < body.length) {
        tailStart = foundIdx;
      } else {
        // History was externally compacted/reset; drop stale epoch pointer.
        epochs.delete(sid);
        epoch = null;
      }
    }

    const stubCache = epoch?.stubbedTools ?? new Map();
    const applyCachedOrOversizedStubs = (slice, baseOffset) => slice.map((m, idx) => {
      if (m?.role !== 'tool') return m;
      const key = messageKey(m, baseOffset + idx);
      if (stubCache.has(key)) return stubCache.get(key);
      const callId = m.source?.callId ?? m.toolCallId;
      const stubbed = archiveSingleToolMessage(sid, m, callMap.get(callId), 3200, 1200);
      if (stubbed !== m) stubCache.set(key, stubbed);
      return stubbed;
    });

    const currentTail = applyCachedOrOversizedStubs(body.slice(tailStart), tailStart);
    const checkpointTokens = epoch ? estimateMessage(epoch.checkpointMsg) : 0;
    const activeEstTokens = sysTokens + toolTokens + checkpointTokens + currentTail.reduce((s, m) => s + estimateMessage(m), 0);
    const density = Number.isFinite(options.density) && options.density > 1 ? Math.min(3.5, options.density) : 1;
    const effectiveActiveTokens = Math.round(activeEstTokens * density);

    if (effectiveActiveTokens <= maxActiveTokens) {
      if (!epoch && stubCache.size === 0) return { messages, changed: false, rolledOver: false };
      if (!epoch && stubCache.size > 0) {
        // Persist stub cache even before first rollover so oversized tool stubs stay byte-identical
        epochs.set(sid, { cutKey: messageKey(body[0], 0), cutIndex: 0, checkpointMsg: null, stubbedTools: stubCache, archivedTokens: 0 });
      }
      const out = epoch?.checkpointMsg
        ? [...systemMsgs, epoch.checkpointMsg, ...currentTail]
        : [...systemMsgs, ...currentTail];
      return { messages: out, changed: true, rolledOver: false, activeTokens: effectiveActiveTokens };
    }

    // Active prompt exceeded fast working window -> roll over a new RAM-RAG epoch in <15 ms (0 LLM calls)!
    const balanced = balancedBoundaries(body);
    const tailBudget = Math.min(DEFAULT_RETAIN_TAIL_TOKENS, Math.floor(maxActiveTokens * 0.2));
    let cut = body.length - 1;
    let tailAcc = estimateMessage(body[body.length - 1]);
    for (let i = body.length - 2; i >= 1; i--) {
      const cost = estimateMessage(body[i]);
      if (tailAcc + cost > tailBudget && balanced[i + 1]) {
        cut = i + 1;
        break;
      }
      tailAcc += cost;
      cut = i;
    }
    // Ensure `cut` lands on a balanced tool boundary (never orphan a tool result).
    while (cut > 1 && !balanced[cut]) cut--;
    if (!balanced[cut] || cut <= tailStart) {
      // Try moving forward to the next balanced boundary before the final message.
      let fwd = Math.max(cut + 1, tailStart + 1);
      while (fwd < body.length && !balanced[fwd]) fwd++;
      if (fwd < body.length && balanced[fwd]) cut = fwd;
    }
    if (cut <= tailStart || cut >= body.length) {
      // Nothing balanced to archive; return current projection.
      const out = epoch?.checkpointMsg
        ? [...systemMsgs, epoch.checkpointMsg, ...currentTail]
        : [...systemMsgs, ...currentTail];
      return { messages: out, changed: Boolean(epoch?.checkpointMsg || stubCache.size), rolledOver: false };
    }

    let currentUserRequest = '';
    for (let i = body.length - 1; i >= 0; i--) {
      const text = humanUserText(body[i]);
      if (text) {
        currentUserRequest = text;
        break;
      }
    }

    const toArchive = body.slice(tailStart, cut);
    const archivedSliceTokens = toArchive.reduce((s, m) => s + estimateMessage(m), 0);
    const syntheticCompactionMsgs = [
      ...systemMsgs,
      ...toArchive,
      { role: 'user', content: [{ type: 'text', text: 'Archive earlier context into RAM-RAG.' }] },
    ];
    const compacted = compactToRamRag(sid, {
      messages: syntheticCompactionMsgs,
      maxTokens: 1600,
      currentUserRequest,
    });
    if (!compacted.text) {
      const out = epoch?.checkpointMsg
        ? [...systemMsgs, epoch.checkpointMsg, ...currentTail]
        : [...systemMsgs, ...currentTail];
      return { messages: out, changed: Boolean(epoch?.checkpointMsg || stubCache.size), rolledOver: false };
    }

    const checkpointMsg = {
      id: `ram-rag-gen-${compacted.gen}`,
      role: 'user',
      source: { kind: 'ram-rag-checkpoint' },
      content: [{ type: 'text', text: compacted.text }],
    };

    // Stub any bulky non-final tool outputs inside the newly kept tail once at rollover (stays stable afterwards).
    const nextStubs = new Map();
    const rawNewTail = body.slice(cut);
    const newTail = rawNewTail.map((m, idx) => {
      if (m?.role !== 'tool') return m;
      const key = messageKey(m, cut + idx);
      if (stubCache.has(key)) {
        const cached = stubCache.get(key);
        nextStubs.set(key, cached);
        return cached;
      }
      const isLast = idx === rawNewTail.length - 1;
      const callId = m.source?.callId ?? m.toolCallId;
      const stubbed = isLast
        ? archiveSingleToolMessage(sid, m, callMap.get(callId), 3200, 1200)
        : archiveSingleToolMessage(sid, m, callMap.get(callId), 0, 0);
      if (stubbed !== m) nextStubs.set(key, stubbed);
      return stubbed;
    });

    const totalBeforeTokens = body.reduce((s, m) => s + estimateMessage(m), 0);
    const totalAfterTokens = estimateMessage(checkpointMsg) + newTail.reduce((s, m) => s + estimateMessage(m), 0);
    const savedTokens = Math.max(0, totalBeforeTokens - totalAfterTokens);

    epochs.set(sid, {
      cutKey: messageKey(body[cut], cut),
      cutIndex: cut,
      checkpointMsg,
      stubbedTools: nextStubs,
      archivedTokens: savedTokens,
    });

    return {
      messages: [...systemMsgs, checkpointMsg, ...newTail],
      changed: true,
      rolledOver: true,
      archivedSliceTokens,
      savedTokens,
      activeTokens: sysTokens + toolTokens + totalAfterTokens,
      compacted,
    };
  }

  /** Format archived context recall results for the `context_recall` Harness tool. */
  function recall(sessionId, { query = '', chunk_id: chunkIdRaw = null, limit = 5 } = {}) {
    const sid = String(sessionId || '');
    if (!hasArchive(sid)) {
      return 'No archived context in RAM for this chat yet.';
    }

    const parsedId = chunkIdRaw !== null && chunkIdRaw !== undefined && String(chunkIdRaw).trim() !== ''
      ? Number(String(chunkIdRaw).replace(/^#?c?/i, ''))
      : null;

    if (Number.isInteger(parsedId) && parsedId > 0) {
      const row = getChunkStmt.get(sid, parsedId);
      if (!row) return `Archived chunk #c${parsedId} was not found in this chat.`;
      const prev = getChunkStmt.get(sid, parsedId - 1);
      const next = getChunkStmt.get(sid, parsedId + 1);
      const parts = [`[#c${row.id} · ${row.title} · ${formatBytes(row.byte_len)}]\n${row.content}`];
      if (prev) parts.push(`\n[Prev #c${prev.id}: ${prev.title}]`);
      if (next) parts.push(`[Next #c${next.id}: ${next.title}]`);
      return parts.join('\n').slice(0, MAX_RECALL_CHARS);
    }

    const q = String(query ?? '').trim();
    const hits = searchChunks(sid, q, limit);
    if (!hits.length) {
      return q ? `No archived context matched "${q}".` : 'No archived context in RAM for this chat yet.';
    }

    const note = '\n\nMore archived chunks exist. Narrow `query` or fetch a specific `chunk_id`.';
    let out = '';
    for (const h of hits) {
      const header = `[#c${h.id} · ${h.title} · ${formatBytes(h.byte_len)}]`;
      const body = q ? clipMultiline(h.content, 1600) : clip(h.content, 160);
      const entryText = `${header}\n${body}`;
      const next = out ? `${out}\n\n${entryText}` : entryText;
      if (next.length + note.length > MAX_RECALL_CHARS) {
        return out ? out + note : entryText.slice(0, MAX_RECALL_CHARS - note.length) + note;
      }
      out = next;
    }
    return out;
  }

  return {
    compactToRamRag,
    projectActiveWindow,
    recall,
    hasArchive,
    activeSavingsTokens,
    clearActiveEpoch,
    stats,
    clearSession,
    close: () => { try { db.close(); } catch { /* ignore */ } },
  };
}
