// Both Qwen4 engines use the same reasoning vocabulary. This check is for
// chat requests only. The Lite engine's loading and memory rules stay separate.
export const isQwen4Instance = instance =>
  ['qwen4exp_q4_lite','qwen4exp'].includes(instance?.arch) ||
  [instance?.model, instance?.modelId, instance?.apiModelId].some(id =>
    /(?:^|[-_/])qwen4(?:-35b-a3b|-gsq|$)/i.test(id ?? ''));

/** THE table of Qwen4's thinking levels (terminal/strata_control/qwen4_family.py EFFORTS, EFFORT_WORDS, EFFORT_CONFIG_KEY; tests/qwen4-family.test.mjs reads that file and pins the two together):
 *  four levels, never collapsed: a request carries reasoning_effort = off | low | high | xhigh as picked, the saved run config says it in the key "effort", and the chat template decides how
 *  serve passes each level (the app only sends the word; serve maps off to enable_thinking false). High is the model's own default (the template defaults to high), in the chat menu and in the saved
 *  config. The words medium and max are NEVER sent (the chat template raises on them): they are put on high and xhigh. */
export const QWEN4_EFFORTS = Object.freeze([
  Object.freeze({ id: 'off', label: 'Off' }),
  Object.freeze({ id: 'low', label: 'Low' }),
  Object.freeze({ id: 'high', label: 'High' }),
  Object.freeze({ id: 'xhigh', label: 'X-High' }),
]);
export const QWEN4_EFFORT_KEY = 'effort';
export const QWEN4_DEFAULT_EFFORT = 'high';
/** The menu's words of the chat (session preference "thinking"): Off, Low, High, X-High. */
export const QWEN4_EFFORT_MENU = Object.freeze(QWEN4_EFFORTS.map(e => e.label));
/** Any word a person, an older chat or a client may carry, as one of the four level ids (case, "x-high", "extra high", on / off / none, true / false; the levels the other models have are
 *  put on the nearest one: minimal is low, medium is high, max is xhigh). Anything unknown is the default. */
export const qwen4EffortWord = level => {
  const key = String(level ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (!key || key === 'undefined') return QWEN4_DEFAULT_EFFORT;
  if (key === 'off' || key === 'none' || key === 'false') return 'off';
  if (key === 'low' || key === 'minimal') return 'low';
  if (key === 'high' || key === 'medium' || key === 'on' || key === 'true') return 'high';
  if (key === 'xhigh' || key === 'extrahigh' || key === 'max') return 'xhigh';
  return QWEN4_DEFAULT_EFFORT;
};
export const qwen4EffortLabel = level => {
  const id = qwen4EffortWord(level);
  return QWEN4_EFFORTS.find(choice => choice.id === id).label;
};
