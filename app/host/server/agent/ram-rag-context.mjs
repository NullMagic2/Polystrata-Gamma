/**
 * In-RAM SQLite (FTS5 + Int8 vector) context archive for zero-LLM compaction.
 *
 * Keeps outgoing local-model prompts under a fast active token budget by
 * archiving older turns and bulky tool outputs into an in-memory SQLite store,
 * pinning a compact deterministic checkpoint for KV-cache reuse, and serving
 * verbatim on-demand lookups via the `context_recall` tool.
 */
import { DatabaseSync } from 'node:sqlite';
import { cosineInt8, embedTextInt8 } from '../cognitive-memory.mjs';
import { CHARS_PER_TOKEN, estimateMessage } from './context-budget.mjs';

export const DEFAULT_MAX_ACTIVE_TOKENS = 24_000;
export const MIN_ACTIVE_TOKENS = 8_192;
export const MAX_ACTIVE_TOKENS = 131_072;

const CHUNK_CHARS = 1_800;
const MIN_ARCHIVE_SOURCE_TOKENS = 480;
const MAX_CHECKPOINT_CHARS = 6_400;
const MAX_RECALL_CHARS = 6_000;
const DEFAULT_RETAIN_TAIL_TOKENS = 3_600;
const LIVE_OVERSIZED_TOOL_CHARS = 18_000;
const ROLLOVER_TOOL_STUB_CHARS = 3_600;
const VECTOR_SCAN_LIMIT = 2_000;
const RRF_K = 60;
const DEFAULT_MAX_RAM_BYTES = 256 * 1024 * 1024;

const RAM_RAG_MARKER = '[RAM-RAG Archive Checkpoint';
const ARCHIVED_STUB_MARKER = '[archived to RAM-RAG';
const RECALL_TOOL = 'context_recall';
const MEDIA_BLOCK_RE = /^(?:image|image_url|input_image|audio|input_audio|video|video_url|file|document)$/i;
const MEDIA_PATH_RE = /(?:^|[\s"'`(])((?:\/|\.{1,2}\/|[A-Za-z]:\\)?[^\s"'`()<>[\]{},;]+?\.(?:mp4|mkv|mov|webm|avi|m4v|mp3|wav|m4a|flac|ogg|opus|aac|png|jpe?g|webp|gif|bmp|pdf))(?=$|[\s"'`),.;:])/giu;

// ---------------------------------------------------------------------------
// Pure text, budget, and message helpers
// ---------------------------------------------------------------------------

export function resolveActiveBudget(contextWindow = 0, env = process.env, configuredMaxTokens = null) {
  if (configuredMaxTokens === 0) return Number.POSITIVE_INFINITY;

  let configured;
  if (Number.isInteger(configuredMaxTokens) && configuredMaxTokens >= MIN_ACTIVE_TOKENS) {
    configured = Math.min(MAX_ACTIVE_TOKENS, configuredMaxTokens);
  } else {
    const raw = Number.parseInt(String(env?.STRATA_RAM_RAG_MAX_ACTIVE_TOKENS ?? ''), 10);
    if (raw === 0) return Number.POSITIVE_INFINITY;
    configured = Number.isFinite(raw) && raw >= MIN_ACTIVE_TOKENS
      ? Math.min(MAX_ACTIVE_TOKENS, raw)
      : DEFAULT_MAX_ACTIVE_TOKENS;
  }

  if (Number.isFinite(contextWindow) && contextWindow > 0) {
    return Math.max(MIN_ACTIVE_TOKENS, Math.min(configured, Math.floor(contextWindow * 0.65)));
  }
  return configured;
}

function clip(text, max) {
  const s = String(text ?? '').replace(/\s+/g, ' ').trim();
  return s.length > max ? `${s.slice(0, Math.max(0, max - 1))}…` : s;
}

function clipMultiline(text, max) {
  const s = String(text ?? '').trim();
  return s.length > max ? `${s.slice(0, Math.max(0, max - 1))}…` : s;
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function queryTerms(query) {
  const raw = String(query ?? '').toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? [];
  const unique = [...new Set(raw.map(t => t.replace(/[^a-z0-9_\u00c0-\u024f]/gi, '')).filter(t => t.length >= 2))];
  const long = unique.filter(t => t.length >= 3);
  return (long.length ? long : unique).slice(0, 14);
}

function toFtsQuery(query) {
  const terms = queryTerms(query);
  return terms.length ? terms.map(t => `"${t}"*`).join(' OR ') : '';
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

function messageBlocks(message) {
  if (Array.isArray(message?.content)) return message.content;
  if (typeof message?.content === 'string') return [{ type: 'text', text: message.content }];
  return [];
}

function messageKey(message, fallbackIndex) {
  if (typeof message?.id === 'string' && message.id) return `id:${message.id}`;
  if (typeof message?.toolCallId === 'string' && message.toolCallId) return `tc:${message.toolCallId}`;
  if (typeof message?.source?.callId === 'string' && message.source.callId) return `sc:${message.source.callId}`;
  if (typeof message?.source?.rpcId === 'string' && message.source.rpcId) return `rpc:${message.source.rpcId}`;
  return `idx:${fallbackIndex}`;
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

function buildToolCallMap(messages) {
  const map = new Map();
  for (const m of messages) {
    if (m?.role !== 'assistant') continue;
    for (const b of messageBlocks(m)) {
      if (b?.type === 'tool-call' && typeof b.id === 'string') {
        const args = parseCallArgs(b.arguments);
        map.set(b.id, { name: b.name, target: callTargetHint(b.name, args), args });
      }
    }
  }
  return map;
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

function mediaKindFromExt(ext) {
  if (/^(?:mp4|mkv|mov|webm|avi|m4v)$/.test(ext)) return 'video';
  if (/^(?:mp3|wav|m4a|flac|ogg|opus|aac)$/.test(ext)) return 'audio';
  if (/^(?:png|jpe?g|webp|gif|bmp)$/.test(ext)) return 'image';
  return 'file';
}

function mediaPointerFromBlock(block) {
  if (!block || typeof block !== 'object') return null;
  const rawType = String(block.type ?? '');
  if (!MEDIA_BLOCK_RE.test(rawType)) return null;

  const kind = /video/i.test(rawType) ? 'video'
    : /audio/i.test(rawType) ? 'audio'
      : /image/i.test(rawType) ? 'image' : 'file';

  const nonData = v => (typeof v === 'string' && !v.startsWith('data:') ? v : null);
  const ref = block.path ?? block.file_path ?? block.filePath
    ?? block.attachment?.path ?? block.attachment?.filePath ?? block.attachment?.name ?? block.attachment?.id
    ?? block.filename ?? block.name
    ?? nonData(block.url) ?? nonData(block.image_url?.url) ?? nonData(block.video_url?.url)
    ?? block.id ?? '(inline attachment)';

  const mime = clip(String(block.mimeType ?? block.mime_type ?? block.attachment?.mimeType ?? ''), 48);
  const safeRef = clip(String(ref), 160);
  return {
    kind,
    ref: safeRef,
    mime,
    text: `[media pointer (${kind}${mime ? `, ${mime}` : ''}): ${safeRef}]`,
  };
}

function extractMediaPathsFromText(text) {
  const found = [];
  for (const m of String(text ?? '').slice(0, 8000).matchAll(MEDIA_PATH_RE)) {
    const p = m[1];
    if (!p || p.startsWith('data:')) continue;
    const ext = p.slice(p.lastIndexOf('.') + 1).toLowerCase();
    found.push({ kind: mediaKindFromExt(ext), ref: clip(p, 160) });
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
  const text = messageBlocks(message)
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
  return messages.slice(start, -1);
}

function findRolloverCut(body, tailStart, maxActiveTokens) {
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

  while (cut > 1 && !balanced[cut]) cut--;
  if (!balanced[cut] || cut <= tailStart) {
    let fwd = Math.max(cut + 1, tailStart + 1);
    while (fwd < body.length && !balanced[fwd]) fwd++;
    if (fwd < body.length && balanced[fwd]) cut = fwd;
  }
  return cut;
}

// ---------------------------------------------------------------------------
// In-RAM SQLite store
// ---------------------------------------------------------------------------

function initDatabase() {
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
      INSERT INTO chunks_fts(rowid, title, target, content)
      VALUES (new.id, new.title, new.target, new.content);
    END;
    CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
      INSERT INTO chunks_fts(chunks_fts, rowid, title, target, content)
      VALUES ('delete', old.id, old.title, old.target, old.content);
    END;
  `);
  return db;
}

/** Create an in-RAM SQLite FTS5 + Int8 vector archive for zero-LLM context compaction. */
export function createRamRagContextStore({ maxBytes = DEFAULT_MAX_RAM_BYTES } = {}) {
  const db = initDatabase();

  const insertStmt = db.prepare(`
    INSERT INTO chunks
      (session_id, compaction_gen, seq, role, tool_name, target, title, content, byte_len, embedding, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);
  const getChunkStmt = db.prepare(`
    SELECT id, session_id, compaction_gen, seq, role, tool_name, target, title, content, byte_len, created_at
    FROM chunks WHERE session_id = ? AND id = ?
  `);
  const recentChunksStmt = db.prepare(`
    SELECT id, compaction_gen, seq, role, tool_name, target, title, content, byte_len, embedding, created_at
    FROM chunks WHERE session_id = ? ORDER BY id DESC LIMIT ?
  `);
  const ftsStmt = db.prepare(`
    SELECT c.id, c.compaction_gen, c.seq, c.role, c.tool_name, c.target, c.title,
           c.content, c.byte_len, c.embedding, c.created_at, bm25(chunks_fts) AS rank
    FROM chunks_fts
    JOIN chunks c ON c.id = chunks_fts.rowid
    WHERE c.session_id = ? AND chunks_fts MATCH ?
    ORDER BY rank ASC
    LIMIT ?
  `);
  const deleteSessionStmt = db.prepare('DELETE FROM chunks WHERE session_id = ?');

  const meta = new Map();
  const epochs = new Map();
  let totalBytes = 0;

  function ensureMeta(sessionId) {
    const sid = String(sessionId || 'default');
    let entry = meta.get(sid);
    if (!entry) {
      entry = {
        gen: 0,
        chunks: 0,
        bytes: 0,
        lastAccess: Date.now(),
        goals: [],
        latestUserRequest: '',
        recentUserRequests: [],
      };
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
    if (sessionId) epochs.delete(String(sessionId));
  }

  function activeSavingsTokens(sessionId) {
    return sessionId ? (epochs.get(String(sessionId))?.archivedTokens ?? 0) : 0;
  }

  function insertTextChunks(sid, gen, seqRef, now, { role, toolName = '', target = '', title, content }) {
    const pieces = splitTextChunks(content, CHUNK_CHARS);
    if (!pieces.length) return null;

    let firstId = null;
    let lastId = null;
    let addedBytes = 0;
    const rows = [];

    for (let p = 0; p < pieces.length; p++) {
      const piece = pieces[p];
      const partTitle = pieces.length > 1 ? `${title} (part ${p + 1}/${pieces.length})` : title;
      const emb = embedTextInt8(`${partTitle} ${target} ${piece.slice(0, 1200)}`);
      const byteLen = Buffer.byteLength(piece, 'utf8');
      const info = insertStmt.run(
        sid, gen, ++seqRef.value, role, toolName, target, partTitle, piece, byteLen,
        Buffer.from(emb.buffer, emb.byteOffset, emb.byteLength), now,
      );
      const id = Number(info.lastInsertRowid);
      if (firstId === null) firstId = id;
      lastId = id;
      addedBytes += byteLen;
      rows.push({ id, role, toolName, target, title: partTitle, content: piece, byteLen });
    }

    return { firstId, lastId, addedBytes, count: pieces.length, rows };
  }

  function searchChunks(sessionId, query, limit = 5) {
    const sid = String(sessionId || '');
    if (!hasArchive(sid)) return [];

    meta.get(sid).lastAccess = Date.now();
    const maxN = Math.max(1, Math.min(12, Number(limit) || 5));
    const q = String(query ?? '').trim();

    const recentRows = recentChunksStmt.all(sid, VECTOR_SCAN_LIMIT);
    if (!recentRows.length) return [];

    if (!q) {
      const primary = recentRows.filter(r => r.role !== 'tool-call');
      const pool = primary.length ? primary : recentRows;
      return pool.slice(0, maxN).map(r => ({ ...r, score: 1 }));
    }

    // FTS5 runs over the entire session table (never clipped by recency limit),
    // then merges with the vector scan pool so early chunks remain searchable.
    const ftsRanks = new Map();
    const candidates = new Map(recentRows.map(r => [r.id, r]));
    const ftsQuery = toFtsQuery(q);
    if (ftsQuery) {
      try {
        const hits = ftsStmt.all(sid, ftsQuery, Math.max(40, maxN * 6));
        hits.forEach((row, idx) => {
          ftsRanks.set(row.id, idx + 1);
          if (!candidates.has(row.id)) candidates.set(row.id, row);
        });
      } catch { /* ignore malformed FTS syntax */ }
    }

    const pool = [...candidates.values()].sort((a, b) => b.id - a.id);
    const qVec = embedTextInt8(q);
    const vecScored = pool.map(row => {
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
      for (const row of pool) {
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

    const total = pool.length;
    const scored = [];
    for (let idx = 0; idx < total; idx++) {
      const row = pool[idx];
      const fRank = ftsRanks.get(row.id);
      const vRank = vecRanks.get(row.id);
      const matched = rowTermHits.get(row.id) ?? [];
      if (!fRank && !vRank && !matched.length) continue;

      let score = 0;
      if (fRank) score += 1.0 / (RRF_K + fRank);
      if (vRank) score += 0.9 / (RRF_K + vRank);
      if (matched.length) {
        let idfSum = 0;
        for (const t of matched) idfSum += Math.log(1 + total / (1 + (termFreq.get(t) ?? 1)));
        score += (matched.length / terms.length) * 0.12 + idfSum * 0.025;
      }
      if (row.role === 'tool' || row.role === 'assistant') score += 0.008;
      score += ((total - idx) / Math.max(1, total)) * 0.002;
      scored.push({ ...row, score });
    }

    scored.sort((a, b) => b.score - a.score || b.id - a.id);
    if (scored.length) return scored.slice(0, maxN);
    return vecScored.slice(0, maxN).map(v => ({ ...candidates.get(v.id), score: v.sim })).filter(Boolean);
  }

  function recordUserRequest(entry, text, chunkId) {
    const summary = clip(text, 320);
    if (!summary) return;
    if (!entry.goals.length) entry.goals.push(clip(text, 420));
    const list = entry.recentUserRequests;
    const dupIdx = list.findIndex(item => item.text.slice(0, 80) === summary.slice(0, 80));
    if (dupIdx >= 0) list.splice(dupIdx, 1);
    list.push({ text: summary, chunkId });
    if (list.length > 6) list.shift();
  }

  function compactToRamRag(sessionId, options = {}) {
    const body = extractBody(options.messages ?? []);
    if (body.length < 2) return { reason: 'insufficient-history' };

    const sourceTokens = body.reduce((sum, m) => sum + estimateMessage(m), 0);
    if (sourceTokens < MIN_ARCHIVE_SOURCE_TOKENS) return { reason: 'too-small' };

    const { sid, entry } = ensureMeta(sessionId);
    const gen = entry.gen + 1;
    const now = Date.now();
    const seqRef = { value: 0 };

    // Seed with any caller-known tool call metadata so boundary tool results keep their toolName.
    const calls = new Map(options.callMap ?? []);
    const userRequests = [];
    const fileOps = new Map();
    const actionLog = [];
    const errors = [];
    const largeOutputs = [];
    const mediaPointers = new Map();
    let latestTodos = null;
    let addedChunks = 0;
    let addedBytes = 0;

    const noteMedia = (kind, ref, chunkId) => {
      if (!ref || (ref === '(inline attachment)' && mediaPointers.size >= 12)) return;
      const key = `${kind}:${ref}`;
      if (!mediaPointers.has(key)) mediaPointers.set(key, { kind, ref, chunkId });
    };

    const add = spec => {
      const res = insertTextChunks(sid, gen, seqRef, now, spec);
      if (!res) return null;
      addedChunks += res.count;
      addedBytes += res.addedBytes;
      return res.firstId;
    };

    db.exec('BEGIN');
    try {
      for (const message of body) {
        if (!message || !['user', 'developer', 'assistant', 'tool'].includes(message.role)) continue;

        for (const block of messageBlocks(message)) {
          if (!block) continue;
          if (block.type === 'reasoning' && message.role === 'assistant') continue;
          if (message.role === 'developer' && ['tool-addition', 'tool-removal'].includes(block.type)) continue;

          if (block.type === 'tool-call' && message.role === 'assistant') {
            const args = parseCallArgs(block.arguments);
            const target = callTargetHint(block.name, args);
            calls.set(block.id, { name: block.name, target, args });
            if (block.name === 'todo_write' && Array.isArray(args.todos)) latestTodos = args.todos;
            // Never archive recursive context_recall calls back into the archive.
            if (block.name === RECALL_TOOL) continue;

            const cid = add({
              role: 'tool-call',
              toolName: block.name,
              target,
              title: `tool call: ${block.name}${target ? ` (${target})` : ''}`,
              content: typeof block.arguments === 'string' ? block.arguments : JSON.stringify(args),
            });
            if (cid && ['edit', 'write', 'read'].includes(block.name) && target) {
              fileOps.set(`${block.name}:${target}`, { tool: block.name, target, status: 'called', chunkId: cid });
            }
            continue;
          }

          if (block.type !== 'text' || typeof block.text !== 'string') {
            const ptr = mediaPointerFromBlock(block);
            if (ptr) {
              const cid = add({
                role: message.role,
                target: ptr.ref,
                title: `${ptr.kind} pointer: ${clip(ptr.ref, 72)}`,
                content: ptr.text,
              });
              if (cid) noteMedia(ptr.kind, ptr.ref, cid);
            }
            continue;
          }

          const text = block.text.trim();
          if (!text || text.includes(RAM_RAG_MARKER)) continue;

          if (message.role === 'user') {
            const isHuman = Boolean(humanUserText(message));
            const title = isHuman
              ? `user: ${clip(text, 72)}`
              : `note (${message.source?.kind ?? 'synthetic'}): ${clip(text, 64)}`;
            const cid = add({ role: isHuman ? 'user' : 'note', title, content: text });
            if (isHuman && cid) {
              userRequests.push({ text, chunkId: cid });
              for (const mp of extractMediaPathsFromText(text)) noteMedia(mp.kind, mp.ref, cid);
            }
          } else if (message.role === 'assistant') {
            const cid = add({ role: 'assistant', title: `assistant: ${clip(text, 72)}`, content: text });
            if (cid) {
              for (const mp of extractMediaPathsFromText(text)) noteMedia(mp.kind, mp.ref, cid);
              const bytes = Buffer.byteLength(text, 'utf8');
              if (bytes >= 2048) largeOutputs.push({ chunkId: cid, role: 'assistant', tool: '', target: clip(text, 64), bytes });
            }
          } else if (message.role === 'tool') {
            const call = calls.get(message.source?.callId ?? message.toolCallId);
            const toolName = call?.name ?? 'tool';
            const target = call?.target ?? '';
            // Never re-archive context_recall outputs or already-archived RAM-RAG stubs.
            if (toolName === RECALL_TOOL || text.includes(ARCHIVED_STUB_MARKER)) continue;

            const failed = isErrorText(text, message);
            const title = `tool result: ${toolName}${target ? ` (${target})` : ''}${failed ? ' [error]' : ''}`;
            const cid = add({ role: 'tool', toolName, target, title, content: text });
            if (!cid) continue;

            const bytes = Buffer.byteLength(text, 'utf8');
            for (const mp of extractMediaPathsFromText(`${target} ${text.slice(0, 4000)}`)) noteMedia(mp.kind, mp.ref, cid);
            if (['edit', 'write', 'read'].includes(toolName) && target) {
              fileOps.set(`${toolName}:${target}`, { tool: toolName, target, status: failed ? 'error' : 'ok', chunkId: cid });
            } else if (toolName !== 'todo_write') {
              actionLog.push({ tool: toolName, target, status: failed ? 'error' : 'ok', chunkId: cid });
            }
            if (failed) errors.push({ source: `${toolName}${target ? ` (${target})` : ''}`, snippet: clip(text, 180), chunkId: cid });
            if (bytes >= 1536) largeOutputs.push({ chunkId: cid, role: 'tool', tool: toolName, target: target || clip(text, 64), bytes });
          } else if (message.role === 'developer') {
            add({ role: 'developer', title: `developer: ${clip(text, 72)}`, content: text });
          }
        }
      }
      db.exec('COMMIT');
    } catch (err) {
      try { db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }

    if (!addedChunks) return { reason: 'no-archivable-content' };

    entry.gen = gen;
    entry.chunks += addedChunks;
    entry.bytes += addedBytes;
    totalBytes += addedBytes;
    for (const u of userRequests) recordUserRequest(entry, u.text, u.chunkId);

    const explicitCurrent = typeof options.currentUserRequest === 'string' ? options.currentUserRequest.trim() : '';
    const latestFromSlice = userRequests.length ? userRequests.at(-1).text.trim() : '';
    const activeUserRequest = clip(explicitCurrent || latestFromSlice || entry.latestUserRequest || entry.goals[0] || '', 900);
    if (explicitCurrent) entry.latestUserRequest = clip(explicitCurrent, 900);
    else if (latestFromSlice) entry.latestUserRequest = clip(latestFromSlice, 900);

    evictIfNeeded(sid);

    const maxChars = Math.min(
      MAX_CHECKPOINT_CHARS,
      Math.max(1200, Math.floor((options.maxTokens ?? 4096) * CHARS_PER_TOKEN * 0.6)),
      Math.floor(sourceTokens * CHARS_PER_TOKEN * 0.45),
    );

    const lines = [
      `${RAM_RAG_MARKER} · gen ${gen} · +${addedChunks} chunks (${formatBytes(addedBytes)}) archived; ${entry.chunks} total (${formatBytes(entry.bytes)}) in RAM]`,
      'Earlier turns and bulky tool outputs are archived verbatim in RAM to keep context short and fast.',
      'Do NOT repeat completed work. Call `context_recall` with a `query` or `chunk_id` (e.g. `{"chunk_id": 14}`) whenever you need exact earlier code, logs, URLs, or tool outputs.',
    ];

    const appendSection = (heading, items) => {
      if (!items.length) return;
      const head = `\n### ${heading}`;
      let curLen = lines.join('\n').length + head.length;
      if (curLen + 24 > maxChars) return;
      const added = [head];
      for (const item of items) {
        const line = `- ${item}`;
        if (curLen + line.length + 1 > maxChars) break;
        added.push(line);
        curLen += line.length + 1;
      }
      if (added.length > 1) lines.push(...added);
    };

    if (activeUserRequest) {
      appendSection('Current User Request (answer THIS request)', [activeUserRequest]);
    }

    const priorUserLines = entry.recentUserRequests
      .filter(u => !activeUserRequest || u.text.slice(0, 80) !== activeUserRequest.slice(0, 80))
      .slice(-4)
      .map(u => `[#c${u.chunkId}] ${u.text}`);
    appendSection('Earlier User Requests (historical context)', priorUserLines);

    if (Array.isArray(latestTodos) && latestTodos.length) {
      appendSection('Checklist State', latestTodos.slice(0, 10).map(t => `[${t.status || 'pending'}] ${clip(t.content ?? t.text ?? '', 140)}`));
    }

    if (fileOps.size) {
      appendSection('Touched Files', [...fileOps.values()].slice(-14).map(f => `${f.tool} \`${f.target}\` (${f.status}) [#c${f.chunkId}]`));
    }

    if (mediaPointers.size) {
      appendSection('Media File Pointers', [...mediaPointers.values()].slice(-10).map(m => `${m.kind}: \`${m.ref}\` [#c${m.chunkId}]`));
    }

    if (actionLog.length) {
      const seen = new Set();
      const actLines = [];
      for (let i = actionLog.length - 1; i >= 0 && actLines.length < 10; i--) {
        const a = actionLog[i];
        const key = `${a.tool}:${a.target}:${a.status}`;
        if (seen.has(key)) continue;
        seen.add(key);
        actLines.unshift(`${a.tool}${a.target ? ` \`${a.target}\`` : ''} -> ${a.status} [#c${a.chunkId}]`);
      }
      appendSection('Recent Tool Outcomes', actLines);
    }

    if (errors.length) {
      appendSection('Errors Observed', errors.slice(-4).map(e => `${e.source}: ${e.snippet} [#c${e.chunkId}]`));
    }

    const focusText = [
      activeUserRequest,
      ...(Array.isArray(latestTodos) ? latestTodos.filter(t => t.status !== 'completed').map(t => t.content ?? '') : []),
    ].join(' ').trim();
    if (focusText) {
      const excerpts = searchChunks(sid, focusText, 4)
        .filter(h => h.role !== 'user')
        .slice(0, 3)
        .map(h => `[#c${h.id} ${h.title}] ${clipMultiline(h.content, 420)}`);
      appendSection('Relevant Archived Excerpts', excerpts);
    }

    if (largeOutputs.length) {
      const top = largeOutputs
        .slice()
        .sort((a, b) => b.bytes - a.bytes)
        .slice(0, 8)
        .map(o => `#c${o.chunkId} ${o.tool || o.role}${o.target ? ` (${o.target})` : ''} · ${formatBytes(o.bytes)}`);
      appendSection('Offloaded Large Outputs (fetch via context_recall)', top);
    }

    const text = lines.join('\n');
    const outputTokens = Math.ceil(text.length / CHARS_PER_TOKEN) + 32;
    if (outputTokens >= Math.floor(sourceTokens * 0.7)) return { reason: 'not-smaller' };

    return {
      text,
      sourceBytes: addedBytes,
      outputBytes: Buffer.byteLength(text, 'utf8'),
      sourceTokens,
      outputTokens,
      archivedChunks: addedChunks,
      totalChunks: entry.chunks,
      totalArchivedBytes: entry.bytes,
      gen,
    };
  }

  function archiveSingleToolMessage(sid, message, callMeta, maxKeepHead, maxKeepTail) {
    if (callMeta?.name === RECALL_TOOL) return message;

    const blocks = Array.isArray(message?.content) ? message.content : [];
    const { entry } = ensureMeta(sid);
    const now = Date.now();
    const threshold = maxKeepHead > 0 ? LIVE_OVERSIZED_TOOL_CHARS : ROLLOVER_TOOL_STUB_CHARS;
    const toolName = callMeta?.name ?? 'tool';
    const target = callMeta?.target ?? '';
    const newBlocks = [];
    let changed = false;

    for (const block of blocks) {
      if (block?.type !== 'text' || typeof block.text !== 'string') {
        const ptr = mediaPointerFromBlock(block);
        if (ptr && maxKeepHead === 0) {
          changed = true;
          newBlocks.push({ type: 'text', text: ptr.text });
        } else {
          newBlocks.push(block);
        }
        continue;
      }

      const text = block.text;
      if (text.length <= threshold || text.includes(ARCHIVED_STUB_MARKER)) {
        newBlocks.push(block);
        continue;
      }

      const seqRef = { value: 0 };
      let res;
      db.exec('BEGIN');
      try {
        res = insertTextChunks(sid, entry.gen, seqRef, now, {
          role: 'tool',
          toolName,
          target,
          title: `tool result: ${toolName}${target ? ` (${target})` : ''}`,
          content: text,
        });
        db.exec('COMMIT');
      } catch (err) {
        try { db.exec('ROLLBACK'); } catch { /* ignore */ }
        throw err;
      }
      if (!res) {
        newBlocks.push(block);
        continue;
      }

      entry.chunks += res.count;
      entry.bytes += res.addedBytes;
      totalBytes += res.addedBytes;
      evictIfNeeded(sid);

      const rangeRef = res.firstId === res.lastId ? `#c${res.firstId}` : `#c${res.firstId}..#c${res.lastId}`;
      const header = `[archived to RAM-RAG ${rangeRef} · ${toolName}${target ? ` (${target})` : ''} · ${formatBytes(res.addedBytes)} — call context_recall({"chunk_id": ${res.firstId}}) or context_recall({"query": "..."}) for exact lines]`;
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
    const callMap = buildToolCallMap(body);

    let epoch = epochs.get(sid) ?? null;
    let tailStart = 0;
    if (epoch) {
      const foundIdx = body.findIndex((m, i) => messageKey(m, i) === epoch.cutKey);
      if (foundIdx > 0 && foundIdx < body.length) {
        tailStart = foundIdx;
      } else {
        epochs.delete(sid);
        epoch = null;
      }
    }

    const stubCache = epoch?.stubbedTools ?? new Map();
    const currentTail = body.slice(tailStart).map((m, idx) => {
      if (m?.role !== 'tool') return m;
      const key = messageKey(m, tailStart + idx);
      if (stubCache.has(key)) return stubCache.get(key);
      const stubbed = archiveSingleToolMessage(sid, m, callMap.get(m.source?.callId ?? m.toolCallId), 3200, 1200);
      if (stubbed !== m) stubCache.set(key, stubbed);
      return stubbed;
    });

    const checkpointTokens = epoch ? estimateMessage(epoch.checkpointMsg) : 0;
    const activeEstTokens = sysTokens + toolTokens + checkpointTokens + currentTail.reduce((s, m) => s + estimateMessage(m), 0);
    const density = Number.isFinite(options.density) && options.density > 1 ? Math.min(3.5, options.density) : 1;
    const effectiveActiveTokens = Math.round(activeEstTokens * density);

    if (effectiveActiveTokens <= maxActiveTokens) {
      if (!epoch && stubCache.size === 0) return { messages, changed: false, rolledOver: false };
      if (!epoch && stubCache.size > 0) {
        epochs.set(sid, { cutKey: messageKey(body[0], 0), cutIndex: 0, checkpointMsg: null, stubbedTools: stubCache, archivedTokens: 0 });
      }
      const out = epoch?.checkpointMsg ? [...systemMsgs, epoch.checkpointMsg, ...currentTail] : [...systemMsgs, ...currentTail];
      return { messages: out, changed: true, rolledOver: false, activeTokens: effectiveActiveTokens };
    }

    const cut = findRolloverCut(body, tailStart, maxActiveTokens);
    if (cut <= tailStart || cut >= body.length) {
      const out = epoch?.checkpointMsg ? [...systemMsgs, epoch.checkpointMsg, ...currentTail] : [...systemMsgs, ...currentTail];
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
    const compacted = compactToRamRag(sid, {
      messages: [
        ...systemMsgs,
        ...toArchive,
        { role: 'user', content: [{ type: 'text', text: 'Archive earlier context into RAM-RAG.' }] },
      ],
      maxTokens: 1600,
      currentUserRequest,
      callMap,
    });
    if (!compacted.text) {
      const out = epoch?.checkpointMsg ? [...systemMsgs, epoch.checkpointMsg, ...currentTail] : [...systemMsgs, ...currentTail];
      return { messages: out, changed: Boolean(epoch?.checkpointMsg || stubCache.size), rolledOver: false };
    }

    const checkpointMsg = {
      id: `ram-rag-gen-${compacted.gen}`,
      role: 'user',
      source: { kind: 'ram-rag-checkpoint' },
      content: [{ type: 'text', text: compacted.text }],
    };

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
      const callMeta = callMap.get(m.source?.callId ?? m.toolCallId);
      const stubbed = isLast
        ? archiveSingleToolMessage(sid, m, callMeta, 3200, 1200)
        : archiveSingleToolMessage(sid, m, callMeta, 0, 0);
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

  function recall(sessionId, { query = '', chunk_id: chunkIdRaw = null, limit = 5 } = {}) {
    const sid = String(sessionId || '');
    if (!hasArchive(sid)) return 'No archived context in RAM for this chat yet.';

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
      const bodyText = q ? clipMultiline(h.content, 1600) : clip(h.content, 160);
      const entryText = `${header}\n${bodyText}`;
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
