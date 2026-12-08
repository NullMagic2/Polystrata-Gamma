export function qwen4WorkReserve(profile: string, ramGiB?: number | null, gpuGiB?: number | null, userRamGiB?: number | null, userGpuMiB?: number | null, shared?: boolean): {ramGiB:number;gpuMiB:number};
export function qwen4ConfigRamReserve(config: object, globalGiB?: number | null): number | null;
