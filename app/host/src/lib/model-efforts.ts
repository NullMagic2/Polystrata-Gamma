/** Shared Qwen4, Muse Glimmer 1.5, and NemoChonk thinking-effort menus and work-reserve helpers for the React UI. */

export const EXTRA_QWEN4_GGUF = [
  'UD-IQ1_M', 'UD-IQ1_S', 'UD-IQ2_M', 'UD-IQ2_S', 'UD-IQ2_XS', 'UD-IQ2_XXS',
  'UD-IQ3_S', 'UD-IQ3_XXS', 'UD-IQ4_NL', 'UD-IQ4_XS', 'UD-Q2_K_XL', 'UD-Q3_K_XL',
  'UD-Q4_K_M', 'UD-Q4_K_S', 'UD-Q4_K_XL', 'UD-Q5_K_M', 'UD-Q5_K_S', 'UD-Q5_K_XL',
  'UD-Q6_K', 'UD-Q6_K_XL', 'UD-Q8_K_XL', 'SC117-UD-IQ2_XS', 'SC117-UD-IQ4_XS',
  'SC117-UD-Q2_K_XL', 'SC117-UD-Q3_K_XL', 'SC117-UD-Q4_K_M', 'SC117-UD-Q4_K_XL',
  'SC117-UD-Q5_K_XL', 'SC117-UD-Q6_K_XL', 'SC117-UD-Q8_K_XL',
];

export const EXTRA_QWEN4_TITLES: Record<string, string> = {
  'SC117-Compact': 'SC117 abliterated \u00b7 Compact',
  'SC117-Balanced': 'SC117 abliterated \u00b7 Balanced',
  'SC117-Ultra': 'SC117 abliterated \u00b7 Ultra',
  'UD-IQ1_M': 'UD-IQ1_M (Unsloth Dynamic GGUF)',
  'UD-IQ1_S': 'UD-IQ1_S (Unsloth Dynamic GGUF)',
  'UD-IQ2_M': 'UD-IQ2_M (Unsloth Dynamic GGUF)',
  'UD-IQ2_S': 'UD-IQ2_S (Unsloth Dynamic GGUF)',
  'UD-IQ2_XS': 'UD-IQ2_XS (Unsloth Dynamic GGUF)',
  'UD-IQ2_XXS': 'UD-IQ2_XXS (Unsloth Dynamic GGUF)',
  'UD-IQ3_S': 'UD-IQ3_S (Unsloth Dynamic GGUF)',
  'UD-IQ3_XXS': 'UD-IQ3_XXS (Unsloth Dynamic GGUF)',
  'UD-IQ4_NL': 'UD-IQ4_NL (Unsloth Dynamic GGUF)',
  'UD-IQ4_XS': 'UD-IQ4_XS (Unsloth Dynamic GGUF)',
  'UD-Q2_K_XL': 'UD-Q2_K_XL (Unsloth Dynamic GGUF)',
  'UD-Q3_K_XL': 'UD-Q3_K_XL (Unsloth Dynamic GGUF)',
  'UD-Q4_K_M': 'UD-Q4_K_M (Unsloth Dynamic GGUF)',
  'UD-Q4_K_S': 'UD-Q4_K_S (Unsloth Dynamic GGUF)',
  'UD-Q4_K_XL': 'UD-Q4_K_XL (Unsloth Dynamic GGUF)',
  'UD-Q5_K_M': 'UD-Q5_K_M (Unsloth Dynamic GGUF)',
  'UD-Q5_K_S': 'UD-Q5_K_S (Unsloth Dynamic GGUF)',
  'UD-Q5_K_XL': 'UD-Q5_K_XL (Unsloth Dynamic GGUF)',
  'UD-Q6_K': 'UD-Q6_K (Unsloth Dynamic GGUF)',
  'UD-Q6_K_XL': 'UD-Q6_K_XL (Unsloth Dynamic GGUF)',
  'UD-Q8_K_XL': 'UD-Q8_K_XL (Unsloth Dynamic GGUF)',
  'SC117-UD-IQ2_XS': 'SC117 abliterated \u00b7 UD-IQ2_XS (Dynamic GGUF)',
  'SC117-UD-IQ4_XS': 'SC117 abliterated \u00b7 UD-IQ4_XS (Dynamic GGUF)',
  'SC117-UD-Q2_K_XL': 'SC117 abliterated \u00b7 UD-Q2_K_XL (Dynamic GGUF)',
  'SC117-UD-Q3_K_XL': 'SC117 abliterated \u00b7 UD-Q3_K_XL (Dynamic GGUF)',
  'SC117-UD-Q4_K_M': 'SC117 abliterated \u00b7 UD-Q4_K_M (Dynamic GGUF)',
  'SC117-UD-Q4_K_XL': 'SC117 abliterated \u00b7 UD-Q4_K_XL (Dynamic GGUF)',
  'SC117-UD-Q5_K_XL': 'SC117 abliterated \u00b7 UD-Q5_K_XL (Dynamic GGUF)',
  'SC117-UD-Q6_K_XL': 'SC117 abliterated \u00b7 UD-Q6_K_XL (Dynamic GGUF)',
  'SC117-UD-Q8_K_XL': 'SC117 abliterated \u00b7 UD-Q8_K_XL (Dynamic GGUF)',
};

export function qwen4WorkReserve(
  profile?: string | null,
  ramGiB?: number | null,
  gpuGiB?: number | null,
  userRamGiB: number | string | null = null,
  userGpuMiB: number | string | null = null,
  shared = false,
): { ramGiB: number; gpuMiB: number } {
  const positive = (value: unknown) => Number.isFinite(Number(value)) && Number(value) > 0;
  const ramMiB =
    userRamGiB !== null && userRamGiB !== undefined && userRamGiB !== '' && Number.isFinite(Number(userRamGiB)) && Number(userRamGiB) >= 0
      ? Math.round(Number(userRamGiB) * 1024)
      : profile === 'performance'
        ? 2048
        : positive(ramGiB)
          ? Math.round(Number(ramGiB) * 1024 * 0.2)
          : 0;
  const ownGpu =
    userGpuMiB !== null && userGpuMiB !== undefined && userGpuMiB !== '' && Number.isFinite(Number(userGpuMiB)) && Number(userGpuMiB) >= 0;
  const workMiB = Number(gpuGiB) > 16 ? Math.floor(Number(gpuGiB) * 1024 * 0.2) : 2048;
  const gpuMiB = ownGpu ? Math.round(Number(userGpuMiB)) : shared ? 0 : profile === 'work' ? workMiB : 0;
  return { ramGiB: ramMiB / 1024, gpuMiB };
}

export interface EffortModelProbe {
  arch?: string | null;
  model?: string | null;
  modelId?: string | null;
  apiModelId?: string | null;
}

export const isQwen4Instance = (instance?: EffortModelProbe | null): boolean =>
  ['qwen4exp_q4_lite', 'qwen4exp'].includes(String(instance?.arch ?? '')) ||
  [instance?.model, instance?.modelId, instance?.apiModelId].some(id =>
    /(?:^|[-_/])qwen4(?:-35b-a3b|-gsq|$)/i.test(id ?? ''),
  );

export const QWEN4_EFFORTS = Object.freeze([
  Object.freeze({ id: 'off', label: 'Off' }),
  Object.freeze({ id: 'low', label: 'Low' }),
  Object.freeze({ id: 'high', label: 'High' }),
  Object.freeze({ id: 'xhigh', label: 'X-High' }),
]);
export const QWEN4_DEFAULT_EFFORT = 'high';
export const QWEN4_EFFORT_MENU = Object.freeze(QWEN4_EFFORTS.map(e => e.label));

export const qwen4EffortWord = (level?: unknown): 'off' | 'low' | 'high' | 'xhigh' => {
  const key = String(level ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (!key || key === 'undefined') return QWEN4_DEFAULT_EFFORT;
  if (key === 'off' || key === 'none' || key === 'false') return 'off';
  if (key === 'low' || key === 'minimal') return 'low';
  if (key === 'high' || key === 'medium' || key === 'on' || key === 'true') return 'high';
  if (key === 'xhigh' || key === 'extrahigh' || key === 'max') return 'xhigh';
  return QWEN4_DEFAULT_EFFORT;
};

export const qwen4EffortLabel = (level?: unknown): string => {
  const id = qwen4EffortWord(level);
  return QWEN4_EFFORTS.find(choice => choice.id === id)?.label ?? 'High';
};

export const isMuseGlimmer = (instance?: EffortModelProbe | null): boolean => {
  const arch = String(instance?.arch ?? '').toLowerCase();
  if (arch === 'muse-glimmer' || arch === 'muse_glimmer') return true;
  return /^(?:muse-glimmer|glimmer)(?:[-_]|$)/i.test(
    instance?.modelId ?? instance?.model ?? instance?.apiModelId ?? '',
  );
};

export const MUSE_EFFORT_MENU = Object.freeze(['Low', 'Medium', 'High', 'X-High']);

export function museEffortWord(value?: unknown): 'low' | 'medium' | 'high' | 'xhigh' {
  const key = String(value ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (key === 'xhigh' || key === 'max' || key === 'maximum') return 'xhigh';
  if (key === 'high') return 'high';
  if (key === 'low' || key === 'off' || key === 'none' || key === 'minimal') return 'low';
  return 'medium';
}

export function museEffortLabel(value?: unknown): string {
  const word = museEffortWord(value);
  return word === 'xhigh' ? 'X-High' : word[0].toUpperCase() + word.slice(1);
}

export const isNemoChonk = (instance?: EffortModelProbe | null): boolean =>
  instance?.arch === 'nemochonk' ||
  /^nemochonk(?:[-_]|$)/i.test(instance?.modelId ?? instance?.model ?? instance?.apiModelId ?? '');

export const NEMO_EFFORT_MENU = Object.freeze(['Low', 'High', 'Max']);
const NEMO_LOCAL_EFFORTS: Record<string, 'low' | 'high' | 'max'> = {
  off: 'low',
  low: 'low',
  medium: 'low',
  high: 'high',
  max: 'max',
};

export function nemoEffortWord(value?: unknown): 'low' | 'high' | 'max' {
  const key = String(value ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (key === 'xhigh' || key === 'maximum') return 'max';
  if (key === 'none' || key === 'minimal') return 'low';
  return Object.prototype.hasOwnProperty.call(NEMO_LOCAL_EFFORTS, key) ? NEMO_LOCAL_EFFORTS[key] : 'low';
}

export function nemoEffortLabel(value?: unknown): string {
  const word = nemoEffortWord(value);
  return word[0].toUpperCase() + word.slice(1);
}
