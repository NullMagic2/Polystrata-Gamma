// Model labels mix hyphens, underscores and spaces. Match "iq4 xs" and "iq4_xs" alike.
function normalize(text: string) {
  return text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[\s._\-·]+/g, '');
}

export function pickerMatch(query: string) {
  const words = query.trim().split(/\s+/).map(normalize).filter(Boolean);
  return (...fields: (string | undefined)[]) => {
    if (!words.length) return true;
    const text = fields.map(field => normalize(field ?? '')).join(' ');
    return words.every(word => text.includes(word));
  };
}
