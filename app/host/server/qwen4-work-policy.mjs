import {capture,flagValue} from './native-user-args.mjs';
/* Pinned catalog extensions shared by browser screens and the Node host; no weights are bundled. */
export const EXTRA_QWEN4_GGUF = ["UD-IQ1_M", "UD-IQ1_S", "UD-IQ2_M", "UD-IQ2_S", "UD-IQ2_XS", "UD-IQ2_XXS", "UD-IQ3_S", "UD-IQ3_XXS", "UD-IQ4_NL", "UD-IQ4_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_M", "UD-Q4_K_S", "UD-Q4_K_XL", "UD-Q5_K_M", "UD-Q5_K_S", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL", "SC117-UD-IQ2_XS", "SC117-UD-IQ4_XS", "SC117-UD-Q2_K_XL", "SC117-UD-Q3_K_XL", "SC117-UD-Q4_K_M", "SC117-UD-Q4_K_XL", "SC117-UD-Q5_K_XL", "SC117-UD-Q6_K_XL", "SC117-UD-Q8_K_XL"];
export const EXTRA_QWEN4_TITLES = {"SC117-Compact": "SC117 abliterated \u00b7 Compact", "SC117-Balanced": "SC117 abliterated \u00b7 Balanced", "SC117-Ultra": "SC117 abliterated \u00b7 Ultra", "UD-IQ1_M": "UD-IQ1_M (Unsloth Dynamic GGUF)", "UD-IQ1_S": "UD-IQ1_S (Unsloth Dynamic GGUF)", "UD-IQ2_M": "UD-IQ2_M (Unsloth Dynamic GGUF)", "UD-IQ2_S": "UD-IQ2_S (Unsloth Dynamic GGUF)", "UD-IQ2_XS": "UD-IQ2_XS (Unsloth Dynamic GGUF)", "UD-IQ2_XXS": "UD-IQ2_XXS (Unsloth Dynamic GGUF)", "UD-IQ3_S": "UD-IQ3_S (Unsloth Dynamic GGUF)", "UD-IQ3_XXS": "UD-IQ3_XXS (Unsloth Dynamic GGUF)", "UD-IQ4_NL": "UD-IQ4_NL (Unsloth Dynamic GGUF)", "UD-IQ4_XS": "UD-IQ4_XS (Unsloth Dynamic GGUF)", "UD-Q2_K_XL": "UD-Q2_K_XL (Unsloth Dynamic GGUF)", "UD-Q3_K_XL": "UD-Q3_K_XL (Unsloth Dynamic GGUF)", "UD-Q4_K_M": "UD-Q4_K_M (Unsloth Dynamic GGUF)", "UD-Q4_K_S": "UD-Q4_K_S (Unsloth Dynamic GGUF)", "UD-Q4_K_XL": "UD-Q4_K_XL (Unsloth Dynamic GGUF)", "UD-Q5_K_M": "UD-Q5_K_M (Unsloth Dynamic GGUF)", "UD-Q5_K_S": "UD-Q5_K_S (Unsloth Dynamic GGUF)", "UD-Q5_K_XL": "UD-Q5_K_XL (Unsloth Dynamic GGUF)", "UD-Q6_K": "UD-Q6_K (Unsloth Dynamic GGUF)", "UD-Q6_K_XL": "UD-Q6_K_XL (Unsloth Dynamic GGUF)", "UD-Q8_K_XL": "UD-Q8_K_XL (Unsloth Dynamic GGUF)", "SC117-UD-IQ2_XS": "SC117 abliterated \u00b7 UD-IQ2_XS (Dynamic GGUF)", "SC117-UD-IQ4_XS": "SC117 abliterated \u00b7 UD-IQ4_XS (Dynamic GGUF)", "SC117-UD-Q2_K_XL": "SC117 abliterated \u00b7 UD-Q2_K_XL (Dynamic GGUF)", "SC117-UD-Q3_K_XL": "SC117 abliterated \u00b7 UD-Q3_K_XL (Dynamic GGUF)", "SC117-UD-Q4_K_M": "SC117 abliterated \u00b7 UD-Q4_K_M (Dynamic GGUF)", "SC117-UD-Q4_K_XL": "SC117 abliterated \u00b7 UD-Q4_K_XL (Dynamic GGUF)", "SC117-UD-Q5_K_XL": "SC117 abliterated \u00b7 UD-Q5_K_XL (Dynamic GGUF)", "SC117-UD-Q6_K_XL": "SC117 abliterated \u00b7 UD-Q6_K_XL (Dynamic GGUF)", "SC117-UD-Q8_K_XL": "SC117 abliterated \u00b7 UD-Q8_K_XL (Dynamic GGUF)"};
/** One memory-reserve rule shared by the launch configuration and its forecast. */
export function qwen4WorkReserve(profile, ramGiB, gpuGiB, userRamGiB = null, userGpuMiB = null, shared = false) {
  const positive = value => Number.isFinite(Number(value)) && Number(value) > 0;
  const ramMiB = userRamGiB !== null && userRamGiB !== undefined && userRamGiB !== '' && Number.isFinite(Number(userRamGiB)) && Number(userRamGiB) >= 0 ? Math.round(Number(userRamGiB) * 1024)
    : profile === 'performance' ? 2048 : positive(ramGiB) ? Math.round(Number(ramGiB) * 1024 * .2) : 0;
  const ownGpu = userGpuMiB !== null && userGpuMiB !== undefined && userGpuMiB !== '' && Number.isFinite(Number(userGpuMiB)) && Number(userGpuMiB) >= 0;
  const workMiB = Number(gpuGiB) > 16 ? Math.floor(Number(gpuGiB) * 1024 * .2) : 2048;
  const gpuMiB = ownGpu ? Math.round(Number(userGpuMiB)) : shared ? 0 : profile === 'work' ? workMiB : 0;
  return { ramGiB: ramMiB / 1024, gpuMiB };
}

/** Resolve the person's RAM reserve before a profile supplies any default. */
export function qwen4ConfigRamReserve(config, globalGiB = null) {
  const mine = capture(config);
  const mib = value => value === null ? null : Number(value) / 1024;
  const choices = [globalGiB, flagValue(mine, '--ram-keep-gib'), mib(flagValue(mine, '--ram-reserve-mib')),
    flagValue(config?.args, '--ram-keep-gib'), mib(flagValue(config?.args, '--ram-reserve-mib')),
    config?.env?.STRATA_RAM_KEEP_GIB, config?.env?.STRATA_RESIDENT_HEADROOM_GIB];
  const own = choices.find(value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)) && Number(value) >= 0);
  return own === undefined ? null : Number(own);
}
