import { AGENT_PROMPT, OS_LINES, PREVIEW_PROMPT } from './preset.mjs';

// Select from the Harness's own, already permission-scoped catalog. This tool
// can only reveal schemas. Calls still go through the normal approval gates.
const core = new Set(['read', 'glob', 'grep', 'bash', 'pwsh', 'edit', 'write', 'ask_user_question']);

// Inline images are model input. Project files still need workspace tools.
export function useLightTools(body, attached, defaultWorkspace, message) {
  return body.mode === 'bypass' && !body.agent && !body.tools && !body.useTools &&
    !attached.length && defaultWorkspace && !/(?:^|\s)@\S/.test(message);
}

function group(name) {
  if (core.has(name)) return 'workspace';
  if (name.startsWith('mcp__strata-visual-browser__')) return 'visual_browser';
  if (name.startsWith('mcp__browser__')) return 'browser';
  if (name.startsWith('mcp__strata-memory__')) return 'memory';
  if (name.startsWith('web_')) return 'web';
  if (name.startsWith('job_')) return 'jobs';
  if (/agent|^send_message$/.test(name) && !name.startsWith('mcp__')) return 'helpers';
  if (['read_image', 'present', 'working_directory'].includes(name)) return 'files';
  if (['get_goal', 'create_goal', 'update_goal', 'todo_write', 'workflow', 'skill'].includes(name)) return 'planning';
  return 'extensions';
}

const shell = new Set(['bash', 'pwsh']);
const browserOpen = 'mcp__strata-visual-browser__browser_open';
const browserNavigate = 'mcp__browser__browser_navigate';

// Read the zone from this turn, never from another chat or a previous client.
function requestZone(session) {
  for (let seq = session?.seq - 1; seq >= 0; seq--) {
    const event = session.eventAt(seq);
    if (event?.type === 'turn/start') break;
    if (event?.type === 'user/message' && event.data.source?.kind === 'user' && event.data.source.clientTimeZone) {
      return event.data.source.clientTimeZone;
    }
  }
}

export const clock = {
  name: 'current_time',
  description: 'Get the current date and time in the user’s time zone or a specified IANA zone.',
  parameters: { type: 'object', properties: { timeZone: { type: 'string' } }, additionalProperties: false },
  output: { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] },
  async execute({ timeZone }, exec) {
    const format = new Intl.DateTimeFormat('sv-SE', {
      timeZone: timeZone ?? requestZone(exec?.agent?.session), dateStyle: 'short', timeStyle: 'medium', hourCycle: 'h23',
    });
    const now = new Date();
    return format.format(now) + ' [' + format.resolvedOptions().timeZone + '] · ' + now.toISOString();
  },
};

// Short first-step schemas describe only existing tools. The registered
// executors, argument validation, sandbox and approval checks are unchanged.
function starter(tool) {
  if (shell.has(tool.name) && tool.parameters?.properties?.command) {
    const { command, description, timeoutMs } = tool.parameters.properties;
    const properties = { command, description: { ...description, description: 'Brief purpose' } };
    if (timeoutMs) properties.timeoutMs = { ...timeoutMs, description: 'Timeout in ms' };
    return { ...tool, parameters: { ...tool.parameters, properties },
      description: 'Run installed tools such as python3, gcc, clang, cargo, cProfile, gprof, Valgrind or perf.' +
        (tool.name === 'bash' ? ' Use polystrata-preview for Linux GUI captures. Never probe displays or authentication files.' : '') };
  }
  if (tool.name === browserOpen) {
    return { ...tool, description: 'Open and read a URL or workspace HTML page in the browser.',
      parameters: { ...tool.parameters, properties: { url: { type: 'string' } }, required: ['url'] } };
  }
  return tool;
}

const groups = ['workspace', 'files', 'web', 'visual_browser', 'browser', 'memory', 'jobs', 'helpers', 'planning', 'extensions'];
export const loader = {
  name: 'load_tools',
  description: 'Load additional tools. Use workspace for files and editing, web for search and fetch, visual_browser for page interaction, files for images and planning for skills and goals.',
  parameters: { type: 'object', properties: { group: { type: 'string', enum: groups } }, required: ['group'], additionalProperties: false },
  output: { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] },
  async execute({ group: requested }) {
    if (!groups.includes(requested)) throw new Error('Choose a listed tool group.');
    return 'Loaded ' + requested + '. Use the available tools to continue.';
  },
};

// Authorization and message history stay in the Harness. Rebuild the small
// set for each turn from successful load calls, including after a restart.
export function projectTools(options) {
  const { tools, messages } = options;
  if (!tools?.some(t => t.name === loader.name)) return options;
  const catalog = tools.filter(t => t.name !== loader.name && t.name !== clock.name && t.name !== 'context_recall');
  const time = tools.find(t => t.name === clock.name && !t.deferLoading);
  const recall = tools.find(t => t.name === 'context_recall' && !t.deferLoading);
  const always = [time, recall].filter(Boolean);
  const full = { ...options, tools: always.length && !options.purpose ? [...catalog, ...always] : catalog };
  if (!options.provider?.startsWith('strata-local') || options.purpose || !messages?.length) return full;
  const start = messages.findLastIndex(m => m.role === 'user' && m.source?.kind === 'user' &&
    !m.source.rpcId?.startsWith('steer-'));
  const id = messages[start]?.source?.rpcId;
  if (!id?.startsWith('req-light-') && !id?.startsWith('req-tools-')) return full;
  const enabled = catalog.filter(t => !t.deferLoading);
  const available = new Set(enabled.map(t => group(t.name)));
  const open = enabled.some(t => t.name === browserOpen) ? browserOpen : browserNavigate;
  const direct = name => shell.has(name) || name === open;
  const selected = new Set();
  const calls = new Map();
  // Keep tool exposure monotonic across active turns so follow-up prompts do not
  // revert the system prompt or tool schema at token 0 and bust the KV/SSM prefix cache.
  let hadToolsTurn = false;
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    if (m.role === 'user' && m.source?.kind === 'user' && m.source.rpcId?.startsWith('req-tools-')) {
      hadToolsTurn = true;
    }
    if (m.source?.kind === 'ram-rag-checkpoint' || m.source?.kind === 'compaction') {
      hadToolsTurn = true;
    }
    if (m.role === 'assistant' && Array.isArray(m.content)) {
      for (const part of m.content) {
        if (part.type !== 'tool-call') continue;
        if (part.name === loader.name) {
          try { calls.set(part.id, JSON.parse(part.arguments).group); } catch { /* malformed call */ }
          continue;
        }
        if (available.has(group(part.name))) selected.add(group(part.name));
      }
    }
    if (m.role === 'tool' && !m.isError) {
      const loaded = calls.get(m.toolCallId ?? m.source?.callId);
      if (available.has(loaded)) selected.add(loaded);
    }
  }
  const light = !hadToolsTurn && id.startsWith('req-light-') && !selected.size;
  if (!light) selected.add('workspace');
  const remaining = groups.filter(g => available.has(g) && !selected.has(g));
  const visible = enabled.filter(t => selected.has(group(t.name)) || direct(t.name))
    .map(t => selected.has(group(t.name)) ? t : starter(t));
  if (time) visible.push(time);
  if (recall) visible.push(recall);
  if (remaining.length) visible.push({
    name: loader.name, description: loader.description,
    parameters: { ...loader.parameters, properties: { group: { type: 'string', enum: remaining } } },
  });
  return { ...options, tools: visible, messages: light ? lightweightPrompt(messages) : messages };
}

// Remove only the app's own agent boilerplate from the initial model call.
// Keep the conversation and personal instructions. Restore the full prompt
// after a shell/browser call or when the model asks for more tools.
const agentOnly = new Set([...AGENT_PROMPT.split('\n\n').slice(1), ...Object.values(OS_LINES), PREVIEW_PROMPT.trim()]);
function lightweightPrompt(messages) {
  return messages.filter(m => !['skill-catalog', 'runtime-context'].includes(m.source?.kind)).map(m => {
    if (m.role !== 'system' || m.source?.kind !== 'system-prompt') return m;
    return { ...m, content: m.content.map(part => {
      if (part.type !== 'text' || !part.text.startsWith('You are a helpful assistant that can work on this computer')) return part;
      const keep = part.text.split('\n\n').filter(p => !agentOnly.has(p));
      return { ...part, text: keep.join('\n\n') + '\nAnswer directly. Use tools when needed.' };
    }) };
  });
}
