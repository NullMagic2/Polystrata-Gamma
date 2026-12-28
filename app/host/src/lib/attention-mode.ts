export type AttentionMode = 'auto' | 'standard' | 'subquadratic';
export type SubquadClsaGroup = '2' | '4';

export const attentionWords: Record<string, string> = {
  auto: 'Automatic',
  standard: 'Standard (Full)',
  subquadratic: 'Subquadratic',
};

export const clsaGroupChoices: SubquadClsaGroup[] = ['2', '4'];

export const clsaGroupWords: Record<SubquadClsaGroup, string> = {
  '2': '2-layer pairs (Recommended)',
  '4': '4-layer groups (Experimental)',
};

const NON_TRANSFORMER_FAMILIES = new Set(['hy4-flash']);

/** Return the supported attention mechanisms for a model family. */
export function attentionChoices(family: string | null | undefined, polyEngine?: boolean): AttentionMode[] | null {
  const name = String(family ?? '').toLowerCase();
  if (!name && !polyEngine) return null;
  if (NON_TRANSFORMER_FAMILIES.has(name)) return null;
  return ['auto', 'standard', 'subquadratic'];
}

export function visibleAttention(choice: string | null | undefined, choices: readonly string[]): string {
  const norm = String(choice ?? 'auto').toLowerCase();
  return choices.includes(norm) ? norm : choices[0];
}

export function visibleClsaGroup(choice: string | null | undefined): SubquadClsaGroup {
  return String(choice ?? '2') === '4' ? '4' : '2';
}
