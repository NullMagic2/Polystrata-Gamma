// Engine child environment only. Preserve explicit tuning and the configured
// inference/SSD parallelism. Zero selects the legacy spin loop on strata-poly.
const waits = {
  balanced: { STRATA_POLY_CPU_SPIN_US: '150', STRATA_POOL_SPIN_US: '1000', STRATA_CPUEXP_SPIN_US: '150' },
  quiet: { STRATA_POLY_CPU_SPIN_US: '30', STRATA_POOL_SPIN_US: '150', STRATA_CPUEXP_SPIN_US: '30',
    OMP_WAIT_POLICY: 'PASSIVE', KMP_BLOCKTIME: '0' },
};

export function validPowerMode(mode) {
  return mode === 'maximum' || mode === 'balanced' || mode === 'quiet';
}

export function applyInferencePower(config, mode, inherited = process.env) {
  if (!validPowerMode(mode) || mode === 'maximum') return;
  const env = { ...config.env };
  for (const [key, value] of Object.entries(waits[mode])) {
    if (env[key] == null && inherited[key] == null) env[key] = value;
  }
  config.env = env;
}
