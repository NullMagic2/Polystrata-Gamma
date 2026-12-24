/**
 * PolyStrata's context plugin for the Harness (plain ESM, loaded by absolute path from the profile, like strata-gate and strata-models).
 *
 * What it fixes (2026-10-22 hands-on test, Gyro-S at 64K):
 *   1. Compaction decided from the Harness's own price of the conversation, 4 characters a token. Code, logs and JSON are about twice as
 *      dense, so a chat the engine had read as 59,048 tokens was priced at 31,794 and compaction started far too late. Here the token meter
 *      is calibrated by what the model server reports for each answer (its real prompt size): the measured size is exact, and what was
 *      added since is priced with the density that measurement showed. Automatic compaction and the manual /compact both measure through
 *      the token meter, so both read the same number as the context meter in the app.
 *   2. The summarising request itself could be bigger than the window ("/compact" sent a 66,507-token prompt to a 65,536 window). The
 *      summary is now asked for in pieces that fit: a message bigger than a piece is cut for the request (the conversation keeps it until
 *      the summary replaces it), the pieces are summarised one after the other, each building on the summary before it, and a piece the
 *      server still refuses is halved and tried again.
 *
 * The plugin wraps the token meter and compaction stream once. At adapter preparation it also removes past and foreign reasoning from the
 * outgoing request, and for local models it sets the request's reply ceiling. The real Harness tests exercise these hooks.
 */
import { existsSync } from 'node:fs';
import { optimizeContext, savedContextOptimizer } from '../context-optimizer.mjs';
import { createRamRagContextStore } from '../ram-rag-context.mjs';
import { clock, loader, projectTools } from '../tool-loading.mjs';
import { replyCap } from '../reply-cut.mjs';
import { densityOf, estimateMessage, estimateTools, isContextOverflow, MAX_DENSITY, pressureNow, promptTokensOf, splitMessages, summaryBudget, usageOfEvent, WINDOW_SLACK, withSummaryLanguage } from '../context-budget.mjs';

export const name = 'strata-context';

/** The routes the host writes for models on this computer (profile.mjs): `strata-local`, `strata-local-<id>`, and their `~s<budget>` copies. */
const isLocalRoute = provider => typeof provider === 'string' && provider.startsWith('strata-local');
export const inject = ['tokenMeter', 'llm'];

/** Real prompt measurements per session: { real, estimated } for the last answer the model server reported. */
const samples = new WeakMap();
const bySessionId = new Map();
const wrapped = new WeakSet();
/** Densities that made a summary request fail on this server, per session id (the next request starts from a more careful one). */
const careful = new Map();

const startsAnswer = m => m?.role === 'user' && (!m.source?.kind || m.source.kind === 'user') &&
  !m.source?.rpcId?.startsWith('steer-');

// These events describe the runtime, never the user's words. Keep the log
// and the actual permission checks intact, including on resumed sessions.
const internalNotice = m => m?.role === 'user' && ['time-context', 'user-approval'].includes(m.source?.kind);

/** Completed same-model reasoning pruned immediately on a cold session resume (chars, ~1K tokens). */
export const COLD_RESUME_REASONING_CHARS = 4_096;
/** Completed same-model reasoning accumulated during a live session before advancing the pinned cutoff (chars, ~8K tokens). */
export const REASONING_BATCH_CHARS = 32_768;

function sameModelMessage(message, provider, model) {
  const source = message?.source;
  return Boolean(source?.provider && source.provider === provider && source.model && source.model === model);
}

function completedReasoningChars(messages, fromIndex, toIndex, provider, model) {
  let chars = 0;
  for (let i = Math.max(0, fromIndex); i < toIndex; i++) {
    const m = messages[i];
    if (m?.role !== 'assistant' || !Array.isArray(m.content)) continue;
    if (provider && model && !sameModelMessage(m, provider, model)) continue;
    for (const block of m.content) if (block?.type === 'reasoning') chars += String(block.text ?? '').length;
  }
  return chars;
}

/**
 * Pin the reasoning-pruning cutoff per live local session so back-to-back user turns stay
 * append-only for KV/SSM prefix reuse, while cold resumes and large reasoning bursts still prune.
 * Returns an index into `options.messages` before which same-model reasoning is stripped.
 */
function reasoningBoundary(options, cutoffs, allowMidSessionBatch = true) {
  const { sessionId, messages, provider, model, purpose } = options ?? {};
  if (purpose !== undefined) return Array.isArray(messages) ? messages.length : 0;
  if (!Array.isArray(messages)) return 0;
  const lastUser = messages.findLastIndex(startsAnswer);
  if (!sessionId || !isLocalRoute(provider)) return lastUser >= 0 ? lastUser : 0;
  if (lastUser <= 0) return 0;
  const key = JSON.stringify([String(sessionId), provider, model]);
  const remember = id => {
    if (!cutoffs.has(key) && cutoffs.size >= 512) cutoffs.delete(cutoffs.keys().next().value);
    cutoffs.set(key, id);
  };
  if (!cutoffs.has(key)) {
    const chars = completedReasoningChars(messages, 0, lastUser, provider, model);
    if (chars >= COLD_RESUME_REASONING_CHARS) {
      remember(messages[lastUser].id ?? null);
      return lastUser;
    }
    remember(null);
    return 0;
  }
  const pinnedId = cutoffs.get(key);
  let pinIdx = pinnedId ? messages.findIndex(m => m?.role === 'user' && m.id === pinnedId) : 0;
  if (pinIdx < 0) pinIdx = 0;
  if (!allowMidSessionBatch) return pinIdx;
  const recentChars = completedReasoningChars(messages, pinIdx, lastUser, provider, model);
  if (recentChars >= REASONING_BATCH_CHARS) {
    remember(messages[lastUser].id ?? null);
    return lastUser;
  }
  return pinIdx;
}

// The Harness prices the saved transcript. Discount only reasoning that is actually
// stripped from outgoing requests, keeping every seq in place so tool pairs and compaction ranges stay aligned.
function visibleMeasurement(session, measured, header, cutoffs = null, ramRag = null) {
  if (!session.eventAt || !session.deriveEventMessage) return measured;
  const active = [];
  const entries = [];
  let removed = 0;
  const nodes = measured.nodes.slice();
  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    const event = session.eventAt(node.seq);
    if (event.type === 'user/message' && internalNotice(event.data)) {
      removed += node.tokens;
      nodes[i] = { ...node, tokens: 0, heuristicTokens: 0 };
      continue;
    }
    if (['user/message', 'assistant/message', 'tool/result'].includes(event.type)) {
      const message = session.deriveEventMessage(event);
      if (message) {
        active.push(message);
        entries.push({ nodeIndex: i, event, message, activeIndex: active.length - 1 });
      }
    }
  }
  const provider = header?.config?.provider;
  const model = header?.config?.model;
  const lastUser = active.findLastIndex(startsAnswer);
  let cutoff = lastUser >= 0 ? lastUser : 0;
  if (cutoffs && session.id && isLocalRoute(provider)) {
    const key = JSON.stringify([String(session.id), provider, model]);
    if (cutoffs.has(key)) {
      const pinnedId = cutoffs.get(key);
      cutoff = pinnedId ? Math.max(0, active.findIndex(m => m?.role === 'user' && m.id === pinnedId)) : 0;
    } else if (lastUser > 0) {
      const chars = completedReasoningChars(active, 0, lastUser, provider, model);
      cutoff = chars >= COLD_RESUME_REASONING_CHARS ? lastUser : 0;
    }
  }
  for (const { nodeIndex, event, message, activeIndex } of entries) {
    if (event.type !== 'assistant/message') continue;
    const isSame = !provider || !model || sameModelMessage(message, provider, model);
    if (isSame && activeIndex >= cutoff) continue;
    const hidden = Array.isArray(message.content) ? message.content.filter(b => b.type === 'reasoning') : [];
    if (!hidden.length) continue;
    const node = nodes[nodeIndex];
    const cost = estimateMessage({ role: 'assistant', content: hidden }) -
      (hidden.length === message.content.length ? 0 : estimateMessage({ role: 'assistant', content: [] }));
    const delta = Math.min(cost, node.heuristicTokens, node.tokens);
    removed += delta;
    nodes[nodeIndex] = { ...node, tokens: node.tokens - delta, heuristicTokens: node.heuristicTokens - delta };
  }
  // Price all offered tools stably. Keeping context_recall present whenever RAM-RAG is enabled
  // ensures the tokenized system+tools prefix never mutates (causing a 0%-reused re-prefill) on first archive.
  const view = projectTools({ ...header?.config, messages: active, tools: header?.tools });
  const ramSavings = ramRag ? Math.max(0, ramRag.activeSavingsTokens(session.id)) : 0;
  if (!removed && !ramSavings && view.tools === header?.tools) return measured;
  const toolTokens = estimateTools(view);
  // Earlier server usage may already exclude past thinking or archived RAM-RAG turns.
  const surfaceTokens = Math.max(0, measured.surfaceTokens - removed - ramSavings);
  return { ...measured, nodes, surfaceTokens, toolTokens, totalTokens: surfaceTokens + toolTokens };
}

// Keep the live model's warm prefix intact across back-to-back turns when a pinned cutoff is supplied,
// while always removing foreign-model reasoning, runtime notices, and compaction reasoning.
// Project a copy only at request time so saved chats still show their thinking.
export function projectForeignReasoning(options, cutoffIndex = null) {
  if (!Array.isArray(options?.messages)) return options;
  const start = options.purpose !== undefined
    ? options.messages.length
    : (cutoffIndex !== null ? cutoffIndex : options.messages.findLastIndex(startsAnswer));
  let changed = false;
  const messages = options.messages.flatMap((message, index) => {
    if (internalNotice(message)) { changed = true; return []; }
    if (message.role !== 'assistant') return [message];
    const { source, content } = message;
    if (options.purpose === undefined && start >= 0 && index >= start &&
        sameModelMessage(message, options.provider, options.model)) return [message];
    const visible = Array.isArray(content) ? content.filter(block => block.type !== 'reasoning') : content;
    if (visible?.length === content?.length && source?.replayState === undefined) return [message];
    changed = true;
    if (Array.isArray(visible) && !visible.length) return [];
    const result = { ...message, content: visible };
    if (source?.replayState !== undefined) {
      const { replayState, ...neutral } = source;
      result.source = neutral;
    }
    return [result];
  });
  return changed ? { ...options, messages } : options;
}

export function apply(ctx, config = {}) {
  const pauseFile = process.env.STRATA_UPDATE_PAUSE_FILE;
  const paused = () => pauseFile && existsSync(pauseFile);
  const pauseReason = 'Agent work is paused for the PolyStrata update.';
  const ramRag = createRamRagContextStore();
  const ramRagEnabled = config.ramRag === true || (config.ramRag !== false && process.env.STRATA_RAM_RAG_COMPACTION === '1');
  const ramRagMaxActiveTokens = Number.isInteger(config.ramRagMaxActiveTokens) ? config.ramRagMaxActiveTokens : null;
  const contextRecallTool = {
    name: 'context_recall',
    description: 'Search or fetch earlier text turns and tool outputs archived in RAM for this chat (including text pointers to video, audio, or image files). Pass `query` for hybrid keyword+semantic search, `chunk_id` (e.g. 14) to fetch an exact chunk verbatim, or omit both to list recent archived chunks.',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Keywords, file path, URL, symbol, or topic to search in archived RAM context.' },
        chunk_id: { type: ['integer', 'string'], description: 'Exact archived chunk ID (e.g. 14 or "#c14") to fetch verbatim.' },
        limit: { type: 'integer', description: 'Maximum chunks to return (1-10, default 5).' },
      },
      additionalProperties: false,
    },
    output: { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] },
    async execute(args, exec) {
      const sid = exec?.agent?.session?.id ?? exec?.sessionId ?? 'default';
      return ramRag.recall(sid, args ?? {});
    },
  };
  if (pauseFile) ctx.on('tools/pre-execute', (exec, next) => paused() ? { kind: 'deny', reason: pauseReason } : next());
  ctx.inject(['tools'], scope => {
    scope.tools.register(loader);
    scope.tools.register(clock);
    if (ramRagEnabled) scope.tools.register(contextRecallTool);
  });
  const meter = ctx.tokenMeter;
  const llm = ctx.llm;
  const optimizer = savedContextOptimizer(config.contextOptimizer);
  const reasoningCutoffs = new Map();
  let optimizing = false;
  let lastOptimization = null;
  const log = (level, text) => { try { ctx.logger?.[level]?.(`strata-context: ${text}`); } catch { /* logging never blocks */ } };
  const clearCutoffs = sessionId => {
    if (!sessionId) return;
    const prefix = JSON.stringify([String(sessionId)]).slice(0, -1) + ',';
    for (const key of reasoningCutoffs.keys()) if (key.startsWith(prefix)) reasoningCutoffs.delete(key);
  };

  // 1. The measured size of the prompt, from the model server's own report for each answer.
  if (meter && typeof meter.measure === 'function' && !wrapped.has(meter)) {
    wrapped.add(meter);
    const original = meter.measure;
    meter.measure = function measure(session, requestHeader) {
      const m = visibleMeasurement(session, original.call(this, session, requestHeader), requestHeader ?? session.requestHeader?.(), reasoningCutoffs, ramRag);
      const sample = samples.get(session);
      if (!sample) return m;
      const now = m.surfaceTokens + (m.toolTokens ?? estimateTools(requestHeader ?? session.requestHeader?.()));
      const total = Math.max(m.totalTokens, pressureNow({ sample, now }));
      if (total <= m.totalTokens) return m;
      const density = densityOf(sample.real, sample.estimated);
      return { ...m, totalTokens: total, nodes: m.nodes.map(n => ({ ...n, tokens: Math.ceil(n.tokens * density) })) };
    };
    ctx.on('session/event', (session, event) => {
      if (event.type === 'model/selection' || (event.type === 'compaction/end' && !event.data?.error)) {
        // The previous prompt was rendered for a different model/adapter or replaced by a compaction summary.
        samples.delete(session);
        if (session.id) {
          bySessionId.delete(String(session.id));
          careful.delete(String(session.id));
          clearCutoffs(session.id);
          ramRag.clearActiveEpoch(session.id);
        }
        return;
      }
      if (event.type !== 'assistant/message') return;
      const real = promptTokensOf(usageOfEvent(event));
      if (!(real > 0)) return;
      try {
        // The request that was just answered saw the conversation without this answer: its price is the surface before the answer's node.
        const m = visibleMeasurement(session, original.call(meter, session), session.requestHeader?.(), reasoningCutoffs, ramRag);
        const heuristic = m.nodes.reduce((n, x) => n + (x.seq === event.seq ? 0 : x.heuristicTokens), 0);
        const estimated = heuristic + (m.toolTokens ?? estimateTools(session.requestHeader?.()));
        if (!(estimated > 0)) return;
        const sample = { real, estimated };
        samples.set(session, sample);
        if (session.id) bySessionId.set(String(session.id), sample);
      } catch (e) { log('warn', `could not record a measurement: ${e.message}`); }
    });
  }

  // 2. A summary request that fits the window.
  if (llm && typeof llm.stream === 'function' && !wrapped.has(llm)) {
    wrapped.add(llm);
    const original = llm.stream;
    llm.stream = function stream(options) {
      if (paused()) throw new Error(pauseReason);
      if (options?.purpose !== 'compaction') return original.call(this, options);
      return summaryStream.call(this, projectForeignReasoning(options), original);
    };
  }

  // 3. A reply that has room to finish (AGENT-LOST, 11-01). The output budget in the profile is what the Harness's compaction sets aside for a
  // reply (30 percent of the window; it reads it from the request header), and the same number was also the ceiling of every request: a thinking
  // model that wrote a 15K-token file after 9K tokens of thinking was cut inside the tool call at 19,660, the unfinished call was dropped and the
  // turn ended with no file and no word. The header (and so compaction) stays as it is; the request that goes to the model server may produce up
  // to half the window, at most 64K tokens (replyCap), and pi-ai still clamps it to what the window has left after the prompt. The agent loop
  // dispatches through the adapter's `streamWithSnapshot`, after the loop has checked the request against its header, so that is where the ceiling
  // is raised, once per adapter, the first time a local route is prepared. A Harness that renames it leaves the ceiling as it was (the test that
  // runs the real Harness fails).
  if (llm && typeof llm.prepareCall === 'function' && !wrapped.has(llm.prepareCall)) {
    const original = llm.prepareCall;
    const raised = new WeakSet();
    const prepare = async function prepareCall(config, signal, configure) {
      if (paused()) throw new Error(pauseReason);
      try { prepareAdapter(config?.provider, raised); } catch (e) { log('warn', `could not prepare the model adapter: ${e.message}`); }
      return original.call(this, config, signal, configure);
    };
    wrapped.add(prepare);
    llm.prepareCall = prepare;
  }
  function prepareAdapter(provider, raised) {
    const adapter = llm.adapters?.get?.(provider)?.adapter;
    if (!adapter || raised.has(adapter) || typeof adapter.streamWithSnapshot !== 'function' || typeof adapter.modelOf !== 'function') return;
    raised.add(adapter);
    const stream = adapter.streamWithSnapshot;
    adapter.streamWithSnapshot = function streamWithSnapshot(options, snapshot) {
      if (paused()) throw new Error(pauseReason);
      let working = projectForeignReasoning(options, reasoningBoundary(options, reasoningCutoffs, !ramRagEnabled));
      let model = null;
      try {
        if (isLocalRoute(options?.provider) && options.purpose === undefined) {
          model = this.modelOf(snapshot, options.provider, options.model);
        }
      } catch { /* model metadata optional */ }

      if (ramRagEnabled && isLocalRoute(options?.provider) && options?.purpose === undefined && Array.isArray(working?.messages)) {
        try {
          const sid = options?.sessionId;
          const own = sid ? bySessionId.get(String(sid)) : null;
          const density = own ? densityOf(own.real, own.estimated) : 1;
          const started = performance.now();
          const proj = ramRag.projectActiveWindow(sid, {
            messages: working.messages,
            contextWindow: model?.contextWindow ?? 0,
            toolTokens: estimateTools({ tools: working.tools }),
            density,
            maxActiveTokens: ramRagMaxActiveTokens,
          });
          if (proj.changed) {
            working = { ...working, messages: proj.messages };
            if (proj.rolledOver) {
              const elapsed = Math.round(performance.now() - started);
              if (sid) {
                bySessionId.delete(String(sid));
                clearCutoffs(sid);
              }
              lastOptimization = {
                sessionId: sid,
                outcome: {
                  state: 'ram-rag',
                  sourceBytes: proj.compacted?.sourceBytes ?? 0,
                  outputBytes: proj.compacted?.outputBytes ?? 0,
                  archivedChunks: proj.compacted?.archivedChunks ?? 0,
                  totalChunks: proj.compacted?.totalChunks ?? 0,
                  durationMs: elapsed,
                },
              };
              log('info', `RAM-RAG active window rollover: archived ${proj.compacted?.archivedChunks ?? 0} chunks, saved ~${proj.savedTokens} tokens -> ~${proj.activeTokens} active (${elapsed} ms, 0 LLM calls)`);
            }
          }
        } catch (e) {
          log('warn', `RAM-RAG active projection skipped: ${e.message}`);
        }
      }

      // Keep context_recall stably present whenever RAM-RAG is enabled so the system+tools KV prefix
      // stays byte-identical before and after the first archive or large-tool stub (prevents 0%-reused re-prefill).
      let next = projectTools(working);
      try {
        if (model && isLocalRoute(options?.provider) && options.purpose === undefined) {
          const asked = options.maxTokens ?? model.maxTokens ?? 0;
          // Raise the profile's default agent budget. It is capped at 32K, even on windows larger than 128K.
          // Auxiliary requests carry a purpose, and callers with a different explicit limit keep it.
          if (model.contextWindow > 0 && asked === model.maxTokens) {
            const cap = replyCap(model.contextWindow, asked);
            if (cap > asked) next = { ...next, maxTokens: cap };
          }
        }
      } catch { /* keep the history projection even if no ceiling is available */ }
      return stream.call(this, next, snapshot);
    };
  }

  // The host asks, with /strata-context, how much of the window the chat holds right now: the same measured number compaction decides on
  // (JSON in the command's text: { tokens, window }). Before a message goes out, and after /compact, so the person is told true figures.
  ctx.inject(['commands'], (commandCtx) => {
    commandCtx.commands.register({
      definitionId: 'strata-context',
      name: 'strata-context',
      description: 'Reports how many tokens the conversation holds now and the size of the model window',
      handler: async (invocation) => {
        try {
          const session = invocation.agent.session;
          const tokens = meter.measure(session).totalTokens;
          const config = session.requestHeader?.()?.config;
          let window = 0;
          if (config) window = (await llm.resolveModelInfo(config.provider, config.model))?.context?.contextWindow ?? 0;
          const outcome = lastOptimization?.sessionId === session.id ? lastOptimization.outcome : null;
          return { kind: 'success', text: JSON.stringify({ tokens, window, ...(outcome ? { optimizer: outcome } : {}) }) };
        } catch (e) { return { kind: 'error', text: `strata-context: ${e.message}` }; }
      },
    });
  });

  /** A finished stream: its chunks, the text it wrote and why it ended. */
  async function drain(iterable) {
    let text = '', finish = null;
    const chunks = [];
    for await (const chunk of iterable) {
      chunks.push(chunk);
      if (chunk.type === 'text-delta') text += chunk.text ?? '';
      else if (chunk.type === 'finish') finish = chunk.reason;
    }
    return { text, finish, chunks };
  }
  const refusedForSize = finish => finish?.kind === 'error' && isContextOverflow(finish.failure ?? finish);

  async function* summaryStream(options, original) {
    if (optimizer.enabled && optimizer.model !== 'builtin' && !optimizing) {
      const started = performance.now();
      optimizing = true;
      let result;
      try { result = await optimizeContext(optimizer, options); }
      catch { result = { reason: 'optimizer-failed' }; }
      finally { optimizing = false; }
      if (paused()) throw new Error(pauseReason);
      options.signal?.throwIfAborted();
      const elapsed = Math.round(performance.now() - started);
      const outcome = result.text
        ? { state: 'selected', sourceBytes: result.sourceBytes, outputBytes: result.outputBytes, durationMs: elapsed }
        : { state: 'fallback', reason: result.reason, durationMs: elapsed };
      lastOptimization = { sessionId: options.sessionId, outcome };
      if (result.text) {
        log('info', `Context Optimizer selected excerpts (${result.sourceBytes} → ${result.outputBytes} bytes, ${elapsed} ms)`);
        yield { type: 'text-delta', index: 0, text: result.text };
        yield { type: 'finish', reason: { kind: 'stop' } };
        return;
      }
      log('info', `Context Optimizer used standard compaction (${result.reason}, ${elapsed} ms)`);
    }
    if (ramRagEnabled && !optimizing) {
      const started = performance.now();
      optimizing = true;
      let result;
      try { result = ramRag.compactToRamRag(options.sessionId, options); }
      catch (err) { result = { reason: err?.message || 'ram-rag-failed' }; }
      finally { optimizing = false; }
      if (paused()) throw new Error(pauseReason);
      options.signal?.throwIfAborted();
      const elapsed = Math.round(performance.now() - started);
      if (result.text) {
        lastOptimization = {
          sessionId: options.sessionId,
          outcome: {
            state: 'ram-rag',
            sourceBytes: result.sourceBytes,
            outputBytes: result.outputBytes,
            archivedChunks: result.archivedChunks,
            totalChunks: result.totalChunks,
            durationMs: elapsed,
          },
        };
        log('info', `RAM-RAG archived ${result.archivedChunks} chunks (${result.sourceBytes} → ${result.outputBytes} bytes, ${elapsed} ms, 0 LLM calls)`);
        yield { type: 'text-delta', index: 0, text: result.text };
        yield { type: 'finish', reason: { kind: 'stop' } };
        return;
      }
      if (result.reason && result.reason !== 'too-small' && result.reason !== 'insufficient-history') {
        log('info', `RAM-RAG skipped (${result.reason}, ${elapsed} ms); using standard compaction`);
      }
    }
    // Default compaction reasoning to 'off' (#7385) so summarization doesn't waste time and tokens thinking ('off' is the Harness effort key in profile.mjs).
    const compactionReasoning = config.compactionReasoning === true || process.env.STRATA_COMPACTION_REASONING === 'on';
    options = { ...options, ...(compactionReasoning ? {} : { reasoningEffort: 'off' }), messages: withSummaryLanguage(options.messages) };   // #4750: the summary follows the conversation's language
    let window = 0;
    try { window = (await llm.resolveModelInfo(options.provider, options.model, options.signal))?.context?.contextWindow ?? 0; } catch { window = 0; }
    const messages = options.messages ?? [];
    const key = String(options.sessionId ?? '');
    const summaryTokens = options.maxTokens ?? 4096;
    if (!(window > 0) || messages.length < 2) { yield* original.call(this, options); return; }
    const own = bySessionId.get(key);
    let density = Math.max(careful.get(key) ?? 1, own ? densityOf(own.real, own.estimated) : 1);
    const price = list => list.reduce((n, m) => n + estimateMessage(m), 0) * density;
    const limit = window - summaryTokens - WINDOW_SLACK;
    // The whole request fits by this price: ask as the Harness would (the model server's cache of the conversation is reused).
    if (price(messages) + estimateTools({ tools: options.tools }) * density <= limit) {
      const first = await drain(original.call(this, options));
      if (!refusedForSize(first.finish)) { for (const chunk of first.chunks) yield chunk; return; }
      density = Math.min(MAX_DENSITY, density * 1.6);
      careful.set(key, density);
      log('warn', 'the summary request did not fit the window; asking in pieces');
    }
    // In pieces. The instruction is the last message; the system prompt, when there is one, the first.
    const instruction = messages[messages.length - 1];
    const system = messages[0]?.role === 'system' ? messages[0] : null;
    const body = messages.slice(system ? 1 : 0, -1);
    let tools = options.tools;
    if (tools && estimateTools({ tools }) * density > window / 3) tools = undefined;   // a long tool list only describes tools: the summary does not need it
    const fixed = (system ? estimateMessage(system) : 0) * density + estimateTools({ tools }) * density + estimateMessage(instruction) * density;
    let budget = summaryBudget({ window, summaryTokens: summaryTokens * 2, systemTokens: fixed, instructionTokens: 0 });
    // Keep completed work across a size retry. Re-split the original messages
    // after that boundary, so a retry never clips an already clipped copy.
    let summarised = 0, summary = '';
    for (let attempt = 0; ; attempt++) {
      const remaining = body.slice(summarised);
      const runs = splitMessages(remaining, Math.max(1024, budget), density);
      log('info', `summarising ${remaining.length} messages in ${runs.length} piece(s) for a ${window}-token window (density ${density.toFixed(2)}, about ${Math.round(budget)} tokens a piece)`);
      let failed = null;
      for (let i = 0; i < runs.length && !failed; i++) {
        options.signal?.throwIfAborted?.();
        const carried = summary ? [{ role: 'user', content: [{ type: 'text', text: `<compacted-summary>\n${summary}\n</compacted-summary>` }] }] : [];
        const { tools: _drop, ...rest } = options;
        const piece = { ...rest, ...(tools ? { tools } : {}), messages: [...(system ? [system] : []), ...carried, ...runs[i], instruction] };
        const { text, finish, chunks } = await drain(original.call(this, piece));
        if (refusedForSize(finish)) { failed = finish; break; }
        // The last piece's answer is the summary the Harness reads; a piece that ended in another error ends the request the same way.
        if (i === runs.length - 1 || finish?.kind === 'error' || finish?.kind === 'aborted') { for (const chunk of chunks) yield chunk; return; }
        summary = text;
        summarised += runs[i].length;
      }
      if (!failed || attempt >= 3) throw Object.assign(new Error(failed?.failure?.message ?? 'the summary request does not fit the window'), { code: 'CONTEXT_WINDOW_EXCEEDED' });
      density = Math.min(MAX_DENSITY, density * 1.6);
      careful.set(key, density);
      budget = Math.max(1024, budget / 2);
      log('warn', `a piece did not fit; asking again with pieces of about ${Math.round(budget)} tokens`);
    }
  }
}
