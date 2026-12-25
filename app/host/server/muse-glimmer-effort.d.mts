export const MUSE_EFFORT_MENU: readonly ['Low', 'Medium', 'High', 'X-High'];
export const MUSE_LOCAL_EFFORTS: Readonly<{ off: 'low'; low: 'low'; medium: 'medium'; high: 'high'; max: 'xhigh' }>;
export function isMuseGlimmer(instance?: { arch?: string | null; model?: string | null; modelId?: string | null; apiModelId?: string | null } | null): boolean;
export function museEffortWord(level?: string | null): 'low' | 'medium' | 'high' | 'xhigh';
export function museEffortLabel(level?: string | null): 'Low' | 'Medium' | 'High' | 'X-High';
