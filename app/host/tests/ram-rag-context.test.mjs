import test from 'node:test';
import assert from 'node:assert/strict';
import { createRamRagContextStore } from '../server/agent/ram-rag-context.mjs';
import { apply as applyContextPlugin } from '../server/agent/plugins/strata-context.mjs';
import { buildProfile, setCompactionChoice, ramRagSettings, DEFAULT_RAM_RAG_ACTIVE_TOKENS } from '../server/agent/profile.mjs';
import { manualDecision, planDecision } from '../server/agent/plugins/strata-gate.mjs';
import { toolVerb } from '../server/agent/events.mjs';

function makeBigConversation() {
  const msgs = [
    { role: 'system', content: [{ type: 'text', text: 'System instructions.' }] },
    {
      role: 'user',
      source: { kind: 'user' },
      content: [
        { type: 'text', text: 'Audit the Plunet order O-83104-ED-004, transcribe /media/interview_ptbr.mp3 and check /clips/walkthrough.mp4 against src/billing/invoice.ts.' },
        { type: 'image', attachment: { id: 'img-9', name: 'dashboard_login.png', mimeType: 'image/png' }, data: 'BASE64_SHOULD_NEVER_BE_STORED_AAAABBBBCCCC' },
      ],
    },
  ];
  for (let i = 0; i < 8; i++) {
    const callId = `call_${i}`;
    msgs.push({
      role: 'assistant',
      content: [
        { type: 'reasoning', text: `Private thinking step ${i} `.repeat(80) },
        { type: 'text', text: `Inspecting step ${i} of the billing and media pipeline.` },
        {
          type: 'tool-call',
          id: callId,
          name: i === 2 ? 'edit' : i === 4 ? 'todo_write' : i === 6 ? 'bash' : 'read',
          arguments: i === 2
            ? JSON.stringify({ file_path: 'src/billing/invoice.ts', old_string: 'tax = 0.1', new_string: 'tax = 0.15' })
            : i === 4
              ? JSON.stringify({ todos: [{ content: 'Update tax rate in invoice.ts', status: 'completed' }, { content: 'Verify Plunet delivery zip', status: 'in_progress' }] })
              : i === 6
                ? JSON.stringify({ command: 'pytest tests/test_invoice.py' })
                : JSON.stringify({ file_path: `src/module_${i}.ts` }),
        },
      ],
    });
    const bigBody = i === 6
      ? 'AssertionError: expected tax_total 115.00 got 110.00 at src/billing/invoice.ts:42\n' + 'trace detail line\n'.repeat(180)
      : `// File src/module_${i}.ts\n` + `export const token_${i} = "payload_${i}_marker";\n`.repeat(140);
    msgs.push({
      role: 'tool',
      toolCallId: callId,
      isError: i === 6,
      content: [{ type: 'text', text: bigBody }],
    });
  }
  msgs.push({ role: 'user', content: [{ type: 'text', text: 'Summarize the conversation above.' }] });
  return msgs;
}

test('RAM-RAG compacts bulky history in milliseconds with zero LLM calls, text-only media pointers, and lossless recall', () => {
  const store = createRamRagContextStore();
  try {
    const messages = makeBigConversation();
    const t0 = performance.now();
    const res = store.compactToRamRag('chat-1', { messages, maxTokens: 4096 });
    const elapsedMs = performance.now() - t0;

    assert.ok(res.text, `expected RAM-RAG checkpoint, got ${JSON.stringify(res)}`);
    assert.ok(elapsedMs < 500, `expected fast CPU compaction, took ${elapsedMs.toFixed(1)} ms`);
    assert.ok(res.outputTokens < res.sourceTokens * 0.3, `expected >70% reduction (${res.sourceTokens} -> ${res.outputTokens})`);
    assert.match(res.text, /RAM-RAG Archive Checkpoint/);
    assert.match(res.text, /O-83104-ED-004/, 'preserves user goal');
    assert.match(res.text, /src\/billing\/invoice\.ts/, 'preserves touched file');
    assert.match(res.text, /Verify Plunet delivery zip/, 'preserves active todo checklist');
    assert.match(res.text, /AssertionError: expected tax_total 115\.00/, 'preserves observed error');
    assert.match(res.text, /audio: `\/media\/interview_ptbr\.mp3`/, 'keeps text-only pointer to audio file');
    assert.match(res.text, /video: `\/clips\/walkthrough\.mp4`/, 'keeps text-only pointer to video file');
    assert.match(res.text, /image: `dashboard_login\.png`/, 'keeps text-only pointer to image attachment');
    assert.equal(res.text.includes('BASE64_SHOULD_NEVER_BE_STORED'), false, 'never stores raw base64 media payloads');
    assert.equal(res.text.includes('Private thinking step'), false, 'never archives private reasoning');

    // Lossless hybrid FTS5 + Int8 vector recall
    const recalled = store.recall('chat-1', { query: 'tax_total invoice.ts 115.00' });
    assert.match(recalled, /AssertionError: expected tax_total 115\.00/);
    assert.match(recalled, /\[#c\d+/);

    // Direct chunk_id recall
    const idMatch = /\[#c(\d+)/.exec(recalled);
    assert.ok(idMatch, 'recall output includes chunk ID');
    const exact = store.recall('chat-1', { chunk_id: idMatch[1] });
    assert.match(exact, /AssertionError: expected tax_total 115\.00/);

    // Media pointer recall
    const mediaRecall = store.recall('chat-1', { query: 'walkthrough.mp4 interview_ptbr.mp3' });
    assert.match(mediaRecall, /interview_ptbr\.mp3/);
    assert.equal(mediaRecall.includes('BASE64_SHOULD_NEVER_BE_STORED'), false);
  } finally {
    store.close();
  }
});

test('strata-context intercepts compaction with zero LLM calls and exposes read-only context_recall only after archiving', async () => {
  const registered = new Map();
  let llmCalls = 0;
  const adapter = {
    modelOf: () => ({ contextWindow: 65536, maxTokens: 9830 }),
    streamWithSnapshot: opts => opts,
  };
  const llm = {
    adapters: new Map([['strata-local', { adapter }]]),
    async resolveModelInfo() { return { context: { contextWindow: 65536 } }; },
    async prepareCall() { return { stream: opts => adapter.streamWithSnapshot(opts) }; },
    async *stream() {
      llmCalls++;
      yield { type: 'text-delta', index: 0, text: 'LLM fallback summary' };
      yield { type: 'finish', reason: { kind: 'stop' } };
    },
  };
  const fakeCtx = {
    llm,
    tokenMeter: null,
    inject: (_deps, fn) => fn({ tools: { register: tool => registered.set(tool.name, tool) }, commands: { register: () => {} } }),
    on: () => {},
  };

  applyContextPlugin(fakeCtx, { ramRag: true });
  assert.ok(registered.has('context_recall'), 'registers context_recall Harness tool');
  const recallTool = registered.get('context_recall');

  // buildProfile enables RAM-RAG compaction by default (and respects STRATA_RAM_RAG_COMPACTION=0)
  const profile = buildProfile({ local: [{ id: 'a', modelId: 'm', baseUrl: 'http://x', context: 65536 }], connections: [] });
  assert.match(profile.patch, /"ramRag": true/);

  // Gate treats context_recall as read-only (null = allow without approval card in Manual or Plan mode)
  assert.equal(manualDecision({ name: 'context_recall', arguments: { query: 'invoice' } }), null);
  assert.equal(planDecision({ name: 'context_recall', arguments: { query: 'invoice' } }), null);
  assert.equal(toolVerb('context_recall', 'running'), 'Recalling archived context');

  // context_recall stays stably present from Turn 1 so the tools prefix never mutates on first archive (preserves KV cache reuse)
  const { stream } = await llm.prepareCall({ provider: 'strata-local' });
  const baseTools = [
    { name: 'read' },
    { name: 'load_tools' },
    { name: 'current_time' },
    { name: 'context_recall' },
  ];
  const before = stream({ provider: 'strata-local', model: 'm', sessionId: 'sess-rag', tools: baseTools, messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }] });
  assert.equal(before.tools.some(t => t.name === 'context_recall'), true, 'present from Turn 1 for KV-prefix stability');

  // Compaction archives to RAM with ZERO LLM calls
  let checkpointText = '';
  for await (const chunk of llm.stream({
    purpose: 'compaction',
    provider: 'strata-local',
    model: 'm',
    sessionId: 'sess-rag',
    messages: makeBigConversation(),
  })) {
    if (chunk.type === 'text-delta') checkpointText += chunk.text;
  }
  assert.equal(llmCalls, 0, 'RAM-RAG compaction made zero LLM calls');
  assert.match(checkpointText, /RAM-RAG Archive Checkpoint/);

  // After compaction, tool list is byte-identical to Turn 1 and recall returns verbatim archived text
  const after = stream({ provider: 'strata-local', model: 'm', sessionId: 'sess-rag', tools: baseTools, messages: [{ role: 'user', content: [{ type: 'text', text: 'next' }] }] });
  assert.deepEqual(after.tools.map(t => t.name), before.tools.map(t => t.name), 'tools prefix unchanged across first archive');

  const recalled = await recallTool.execute({ query: 'payload_3_marker' }, { agent: { session: { id: 'sess-rag' } } });
  assert.match(recalled, /payload_3_marker/);
});

test('active RAM-RAG working window caps a 100K-token 204K-window chat down to <10K immediately with KV-stable epochs', async () => {
  const registered = new Map();
  const adapter = {
    modelOf: () => ({ contextWindow: 204800, maxTokens: 16384 }),
    streamWithSnapshot: opts => opts,
  };
  const llm = {
    adapters: new Map([['strata-local', { adapter }]]),
    async resolveModelInfo() { return { context: { contextWindow: 204800 } }; },
    async prepareCall() { return { stream: opts => adapter.streamWithSnapshot(opts) }; },
    async *stream() { throw new Error('LLM compaction should never run during active RAM-RAG rollover'); },
  };
  const fakeCtx = {
    llm,
    tokenMeter: null,
    inject: (_deps, fn) => fn({ tools: { register: tool => registered.set(tool.name, tool) }, commands: { register: () => {} } }),
    on: () => {},
  };

  applyContextPlugin(fakeCtx, { ramRag: true });
  const { stream } = await llm.prepareCall({ provider: 'strata-local' });
  const recallTool = registered.get('context_recall');
  const tools = [{ name: 'read' }, { name: 'bash' }, { name: 'load_tools' }, { name: 'current_time' }, { name: 'context_recall' }];

  // Build a realistic ~100K-token conversation with old screenshots + bulky tool outputs
  const hugeMessages = [
    { id: 'sys-0', role: 'system', content: [{ type: 'text', text: 'System instructions.' }] },
    {
      id: 'u-0',
      role: 'user',
      source: { kind: 'user' },
      content: [
        { type: 'text', text: 'Inspect Plunet job O-83104-ED-004 and review /audio/call_pt.wav plus /video/review.mp4.' },
        { type: 'image', attachment: { id: 'old-shot-1', name: 'old_page_1.png', mimeType: 'image/png' } },
      ],
    },
  ];
  for (let i = 0; i < 24; i++) {
    const cid = `tc_${i}`;
    hugeMessages.push({
      id: `a-${i}`,
      role: 'assistant',
      source: { provider: 'strata-local', model: 'nemochonk' },
      content: [
        { type: 'reasoning', text: `Long reasoning chain ${i} `.repeat(150) },
        { type: 'text', text: `Checking step ${i}.` },
        { type: 'tool-call', id: cid, name: 'bash', arguments: JSON.stringify({ command: `cat report_${i}.log` }) },
      ],
    });
    hugeMessages.push({
      id: `t-${i}`,
      role: 'tool',
      toolCallId: cid,
      content: [{ type: 'text', text: `UNIQUE_FACT_${i}_TOKEN=ALPHA_${i * 7}\n` + 'log line payload data 0123456789\n'.repeat(450) }],
    });
  }
  hugeMessages.push({
    id: 'u-final',
    role: 'user',
    source: { kind: 'user' },
    content: [{ type: 'text', text: 'What was UNIQUE_FACT_2_TOKEN?' }],
  });

  const t0 = performance.now();
  const out1 = stream({ provider: 'strata-local', model: 'nemochonk', sessionId: 'sess-100k', tools, messages: hugeMessages });
  const elapsedMs = performance.now() - t0;

  assert.ok(elapsedMs < 250, `active rollover should finish in milliseconds, took ${elapsedMs.toFixed(1)} ms`);
  const outChars = JSON.stringify(out1.messages).length;
  assert.ok(outChars < 32_000, `expected <8K tokens (<32K chars) sent to engine, got ${outChars} chars`);
  assert.equal(out1.tools.some(t => t.name === 'context_recall'), true, 'context_recall exposed immediately on rollover turn');
  assert.equal(out1.messages[0].role, 'system');
  assert.match(out1.messages[1].content[0].text, /RAM-RAG Archive Checkpoint/);
  assert.match(out1.messages[1].content[0].text, /old_page_1\.png/, 'old screenshot preserved as text pointer');
  assert.equal(out1.messages.some(m => Array.isArray(m.content) && m.content.some(b => b.type === 'image')), false, 'old image blocks not re-sent');

  // Verify zero orphaned tool results in projected messages
  let openCalls = 0;
  for (const m of out1.messages) {
    if (m.role === 'assistant' && Array.isArray(m.content)) openCalls += m.content.filter(b => b.type === 'tool-call').length;
    if (m.role === 'tool') {
      assert.ok(openCalls > 0, 'never orphan a tool result without its assistant tool-call');
      openCalls--;
    }
  }

  // Next turn appends one assistant+user turn: pinned checkpoint stays BYTE-IDENTICAL for 99% KV cache reuse!
  const nextMessages = [
    ...hugeMessages,
    { id: 'a-final', role: 'assistant', source: { provider: 'strata-local', model: 'nemochonk' }, content: [{ type: 'reasoning', text: 'x'.repeat(40000) }, { type: 'text', text: 'Let me check.' }] },
    { id: 'u-next', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'Continue.' }] },
  ];
  const out2 = stream({ provider: 'strata-local', model: 'nemochonk', sessionId: 'sess-100k', tools, messages: nextMessages });
  assert.deepEqual(out2.messages[1], out1.messages[1], 'pinned RAM-RAG checkpoint stays byte-identical across turns for KV reuse');

  // Lossless recall of turn #2 from 80K+ tokens back
  const recalled = await recallTool.execute({ query: 'UNIQUE_FACT_2_TOKEN' }, { agent: { session: { id: 'sess-100k' } } });
  assert.match(recalled, /UNIQUE_FACT_2_TOKEN=ALPHA_14/);
});

test('configurable RAM-RAG active context cap supports custom limits, Off (0), and profile signature updates', () => {
  try {
    setCompactionChoice({});
    const def = ramRagSettings({});
    assert.equal(def.enabled, true);
    assert.equal(def.activeTokens, DEFAULT_RAM_RAG_ACTIVE_TOKENS);
    const pDefault = buildProfile({});

    setCompactionChoice({ ramRagActiveTokens: 32768 });
    assert.equal(ramRagSettings({}).activeTokens, 32768);
    const p32k = buildProfile({});
    assert.notEqual(p32k.toolsSignature, pDefault.toolsSignature, 'changing active cap updates toolsSignature');
    assert.match(p32k.patch, /"ramRagMaxActiveTokens": 32768/);

    setCompactionChoice({ ramRagActiveTokens: 0 });
    assert.equal(ramRagSettings({}).activeTokens, 0);
    const pOffCap = buildProfile({});
    assert.notEqual(pOffCap.toolsSignature, p32k.toolsSignature);
    assert.match(pOffCap.patch, /"ramRagMaxActiveTokens": 0/);

    setCompactionChoice({ ramRagEnabled: false });
    assert.equal(ramRagSettings({}).enabled, false);
    const pDisabled = buildProfile({});
    assert.notEqual(pDisabled.toolsSignature, pDefault.toolsSignature);
    assert.equal(pDisabled.patch.includes('"ramRag": true'), false);

    // Verify projectActiveWindow respects maxActiveTokens = 0 (off) vs 16384 (tight)
    const rag = createRamRagContextStore();
    const msgs = [
      { id: 'sys', role: 'system', content: [{ type: 'text', text: 'System.' }] },
    ];
    for (let i = 0; i < 16; i++) {
      msgs.push({ id: `u-${i}`, role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: `User turn ${i}: ` + 'alpha beta gamma delta '.repeat(120) }] });
      msgs.push({ id: `a-${i}`, role: 'assistant', content: [{ type: 'text', text: `Assistant reply ${i}: ` + 'epsilon zeta eta theta '.repeat(120) }] });
    }
    const disabledProj = rag.projectActiveWindow('sess-cfg-off', { messages: msgs, contextWindow: 204800, maxActiveTokens: 0 });
    assert.equal(disabledProj.rolledOver, false, 'cap=0 disables active rollover');

    const cappedProj = rag.projectActiveWindow('sess-cfg-16k', { messages: msgs, contextWindow: 204800, maxActiveTokens: 16384 });
    assert.equal(cappedProj.rolledOver, true, 'cap=16384 triggers active rollover');
    assert.ok(cappedProj.changed);
    assert.ok(cappedProj.savedTokens > 0);

    const relaxedProj = rag.projectActiveWindow('sess-cfg-64k', { messages: msgs, contextWindow: 204800, maxActiveTokens: 65536 });
    assert.equal(relaxedProj.rolledOver, false, 'cap=65536 leaves a ~22K chat unrolled');
  } finally {
    setCompactionChoice({});
  }
});

test('multi-rollover tool-heavy turns keep the CURRENT user question active and ignore synthetic tool-image user wrappers', () => {
  const rag = createRamRagContextStore();
  const msgs = [
    { id: 'sys', role: 'system', content: [{ type: 'text', text: 'System.' }] },
    { id: 'u-old', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'What do you like the most in our document?' }] },
  ];
  for (let i = 0; i < 8; i++) {
    msgs.push({ id: `a-old-${i}`, role: 'assistant', content: [{ type: 'tool-call', id: `old_${i}`, name: 'read', arguments: '{}' }] });
    msgs.push({ id: `t-old-${i}`, role: 'tool', source: { callId: `old_${i}` }, content: [{ type: 'text', text: `Old doc chunk ${i}: ` + 'lorem ipsum dolor sit amet '.repeat(260) }] });
  }
  msgs.push({ id: 'a-old-final', role: 'assistant', content: [{ type: 'text', text: 'I like the heartfelt tribute section.' }] });

  // Rollover #1 during older turn
  const gen1 = rag.projectActiveWindow('sess-multi', { messages: msgs, contextWindow: 204800, maxActiveTokens: 12288 });
  assert.equal(gen1.rolledOver, true);

  // User asks a brand new question (with realistic Harness `req-tools-*` rpcId), followed by many tool calls + a synthetic tool-image user message
  msgs.push({ id: 'u-cur', role: 'user', source: { kind: 'user', rpcId: 'req-tools-42' }, content: [{ type: 'text', text: 'Who is Ángel Grácia?' }] });
  for (let i = 0; i < 12; i++) {
    msgs.push({ id: `a-cur-${i}`, role: 'assistant', content: [{ type: 'tool-call', id: `cur_${i}`, name: 'web_fetch', arguments: `{"url":"https://example.com/${i}"}` }] });
    msgs.push({ id: `t-cur-${i}`, role: 'tool', source: { callId: `cur_${i}` }, content: [{ type: 'text', text: `Fetched biography data ${i}: ` + 'seawater promoter spanish researcher '.repeat(260) }] });
  }
  // Rollover #2 mid-turn
  const gen2 = rag.projectActiveWindow('sess-multi', { messages: msgs, contextWindow: 204800, maxActiveTokens: 12288 });
  assert.equal(gen2.rolledOver, true);
  const cp2 = gen2.messages.find(m => m?.source?.kind === 'ram-rag-checkpoint')?.content?.[0]?.text ?? '';
  assert.match(cp2, /Current User Request \(answer THIS request\)[\s\S]*Who is Ángel Grácia\?/);

  // More tool calls + synthetic tool-image wrapper, triggering Rollover #3 with NO human user message in the new slice!
  for (let i = 12; i < 24; i++) {
    msgs.push({ id: `a-cur-${i}`, role: 'assistant', content: [{ type: 'tool-call', id: `cur_${i}`, name: 'read_image', arguments: `{"path":"angel_${i}.jpg"}` }] });
    msgs.push({ id: `t-cur-${i}`, role: 'tool', source: { callId: `cur_${i}` }, content: [{ type: 'text', text: `Loaded image ${i}: ` + 'image metadata biography '.repeat(260) }] });
    if (i === 23) {
      msgs.push({
        id: 'u-syn-img',
        role: 'user',
        content: [
          { type: 'text', text: 'Attached image(s) from tool result:' },
          { type: 'image', attachment: { id: 'img-1', name: 'angel_gracia.jpg', mimeType: 'image/jpeg' } },
        ],
      });
    }
  }
  const gen3 = rag.projectActiveWindow('sess-multi', { messages: msgs, contextWindow: 204800, maxActiveTokens: 12288 });
  assert.equal(gen3.rolledOver, true);
  const cp3 = gen3.messages.find(m => m?.source?.kind === 'ram-rag-checkpoint')?.content?.[0]?.text ?? '';
  assert.match(cp3, /Current User Request \(answer THIS request\)[\s\S]*Who is Ángel Grácia\?/, 'gen 3 preserves CURRENT user question');
  assert.equal(cp3.includes('Original goal: What do you like'), false, 'never resurrects an old completed question as the active goal');
  assert.equal(cp3.includes('Current User Request (answer THIS request)\n- Attached image'), false, 'never mistakes synthetic tool-image wrapper for user question');
});

test('never recursively archives context_recall or RAM-RAG stubs, keeps early chunks searchable past 800+, and retains prior task across Continue', () => {
  const rag = createRamRagContextStore();
  try {
    const msgs = [
      { id: 'sys', role: 'system', content: [{ type: 'text', text: 'System.' }] },
      { id: 'u-greek', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'Translate the Greek passage from homer_odyssey_book1.txt into Portuguese and update reference.md.' }] },
    ];

    // Turn 1: real tool output + giant stub + recursive context_recall calls/results
    msgs.push({
      id: 'a-read',
      role: 'assistant',
      content: [
        { type: 'tool-call', id: 'c_read', name: 'read', arguments: JSON.stringify({ file_path: 'homer_odyssey_book1.txt' }) },
        { type: 'tool-call', id: 'c_rec1', name: 'context_recall', arguments: JSON.stringify({ query: 'homer_odyssey_book1' }) },
      ],
    });
    msgs.push({
      id: 't-read',
      role: 'tool',
      toolCallId: 'c_read',
      content: [{ type: 'text', text: 'UNIQUE_GREEK_ANCHOR_LINE: andra moi ennepe mousa\n' + 'greek hexameter line\n'.repeat(220) }],
    });
    msgs.push({
      id: 't-rec1',
      role: 'tool',
      toolCallId: 'c_rec1',
      content: [{ type: 'text', text: '[#c1 · tool result: read] NESTED_RECALL_POISON_MARKER\n' + 'repeated recall snippet\n'.repeat(400) }],
    });

    // Already-stubbed tool output should also never be re-archived
    msgs.push({
      id: 'a-stub',
      role: 'assistant',
      content: [{ type: 'tool-call', id: 'c_stub', name: 'bash', arguments: JSON.stringify({ command: 'cat huge.log' }) }],
    });
    msgs.push({
      id: 't-stub',
      role: 'tool',
      toolCallId: 'c_stub',
      content: [{ type: 'text', text: '[archived to RAM-RAG #c9..#c12 · bash (cat huge.log) · 20 KB — call context_recall({"chunk_id": 9})]\nSTUB_WRAPPER_SHOULD_NOT_REARCHIVE' }],
    });

    // Pad with enough real turns to push archive well past 850 chunks
    for (let i = 0; i < 45; i++) {
      msgs.push({ id: `a-pad-${i}`, role: 'assistant', content: [{ type: 'tool-call', id: `pad_${i}`, name: 'bash', arguments: JSON.stringify({ command: `echo step_${i}` }) }] });
      msgs.push({ id: `t-pad-${i}`, role: 'tool', toolCallId: `pad_${i}`, content: [{ type: 'text', text: `padding output ${i}\n` + 'filler text for rollover testing 0123456789abcdef\n'.repeat(450) }] });
    }

    // Trigger rollover #1
    const r1 = rag.projectActiveWindow('sess-norecurse', { messages: msgs, contextWindow: 204800, maxActiveTokens: 12288 });
    assert.equal(r1.rolledOver, true);

    // User replies with a short continuation ("Continue"), followed by more tool turns -> rollover #2
    msgs.push({ id: 'u-cont', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'Continue' }] });
    for (let i = 45; i < 65; i++) {
      msgs.push({ id: `a-pad-${i}`, role: 'assistant', content: [{ type: 'tool-call', id: `pad_${i}`, name: 'bash', arguments: JSON.stringify({ command: `echo step_${i}` }) }] });
      msgs.push({ id: `t-pad-${i}`, role: 'tool', toolCallId: `pad_${i}`, content: [{ type: 'text', text: `later output ${i}\n` + 'more filler text for rollover testing 0123456789abcdef\n'.repeat(450) }] });
    }
    const r2 = rag.projectActiveWindow('sess-norecurse', { messages: msgs, contextWindow: 204800, maxActiveTokens: 12288 });
    assert.equal(r2.rolledOver, true);

    const st = rag.stats('sess-norecurse');
    assert.ok(st.chunks > 850, `expected >850 archived chunks to test past old 800-row cliff, got ${st.chunks}`);

    // 1. Neither nested context_recall output nor stub wrappers were archived
    assert.equal(rag.recall('sess-norecurse', { query: 'NESTED_RECALL_POISON_MARKER' }).includes('NESTED_RECALL_POISON_MARKER'), false, 'context_recall results must never be recursively archived');
    assert.equal(rag.recall('sess-norecurse', { query: 'STUB_WRAPPER_SHOULD_NOT_REARCHIVE' }).includes('STUB_WRAPPER_SHOULD_NOT_REARCHIVE'), false, 'already-stubbed outputs must never be re-archived');

    // 2. Original early chunk (#c1..#c5) is still searchable via FTS5 even with >850 chunks
    const found = rag.recall('sess-norecurse', { query: 'UNIQUE_GREEK_ANCHOR_LINE' });
    assert.match(found, /UNIQUE_GREEK_ANCHOR_LINE: andra moi ennepe mousa/, 'early chunk remains searchable beyond 800 chunks');

    // 3. Checkpoint after "Continue" retains the earlier substantive Greek translation request with its chunk ID
    const cp2 = r2.messages.find(m => m?.source?.kind === 'ram-rag-checkpoint')?.content?.[0]?.text ?? '';
    assert.match(cp2, /Current User Request \(answer THIS request\)[\s\S]*Continue/);
    assert.match(cp2, /Earlier User Requests[\s\S]*\[#c\d+\][\s\S]*homer_odyssey_book1\.txt/, 'keeps prior substantive task prompt visible after Continue');
  } finally {
    rag.close();
  }
});
