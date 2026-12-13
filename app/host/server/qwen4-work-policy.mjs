import {capture,flagValue} from './native-user-args.mjs';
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
