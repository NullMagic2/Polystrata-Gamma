export function isQwen4Instance(instance?: {
  arch?: string | null; model?: string | null; modelId?: string | null; apiModelId?: string | null;
} | null): boolean;
export const QWEN4_EFFORT_MENU: readonly string[];
export function qwen4EffortLabel(level?: string | null): string;
