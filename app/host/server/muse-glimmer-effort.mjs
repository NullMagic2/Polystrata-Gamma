// Meta Muse Glimmer 1.5 (chat_template.jinja): reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}.
export const isMuseGlimmer = instance => {
  const arch = String(instance?.arch ?? '').toLowerCase();
  if (arch === 'muse-glimmer' || arch === 'muse_glimmer') return true;
  return /^(?:muse-glimmer|glimmer)(?:[-_]|$)/i.test(instance?.modelId ?? instance?.model ?? instance?.apiModelId ?? '');
};

export const MUSE_EFFORT_MENU = Object.freeze(['Low', 'Medium', 'High', 'X-High']);
export const MUSE_LOCAL_EFFORTS = Object.freeze({ off: 'low', low: 'low', medium: 'medium', high: 'high', max: 'xhigh' });

export function museEffortWord(value) {
  const key = String(value ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (key === 'xhigh' || key === 'max' || key === 'maximum') return 'xhigh';
  if (key === 'high') return 'high';
  if (key === 'low' || key === 'off' || key === 'none' || key === 'minimal') return 'low';
  return 'medium';
}

export function museEffortLabel(value) {
  const word = museEffortWord(value);
  return word === 'xhigh' ? 'X-High' : word[0].toUpperCase() + word.slice(1);
}
