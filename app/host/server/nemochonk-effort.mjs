// The same Tekken template is used by the Hub, Studio and Maya builds.
export const isNemoChonk = instance => instance?.arch === 'nemochonk' ||
  /^nemochonk(?:[-_]|$)/i.test(instance?.modelId ?? instance?.model ?? instance?.apiModelId ?? '');

export const NEMO_EFFORT_MENU = Object.freeze(['Low', 'High', 'Max']);
// Default 'Medium' chat preference maps to NemoChonk's concise 'low' effort so routine turns and tool loops
// do not spend thousands of tokens deliberating at 'high'; 'High' and 'Max' remain explicitly selectable.
export const NEMO_LOCAL_EFFORTS = Object.freeze({off:'low', low:'low', medium:'low', high:'high', max:'max'});

export function nemoEffortWord(value) {
  const key = String(value ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (key === 'xhigh' || key === 'maximum') return 'max';
  if (key === 'none' || key === 'minimal') return 'low';
  return Object.hasOwn(NEMO_LOCAL_EFFORTS, key) ? NEMO_LOCAL_EFFORTS[key] : 'low';
}

export function nemoEffortLabel(value) {
  const word = nemoEffortWord(value);
  return word[0].toUpperCase() + word.slice(1);
}
