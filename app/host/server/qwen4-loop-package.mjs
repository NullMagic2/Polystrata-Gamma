import {existsSync} from 'node:fs';
import {join} from 'node:path';
export const LOOP_FILE='Qwen4-35B-A3B-Loop.safetensors';
// This marker is shipped only with the validated engine, never with stock Control.
export function qwen4LoopPackageReady(root=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
 return process.platform==='linux' && !!root && ['strata',LOOP_FILE,'loop-supported.json'].every(f=>existsSync(join(root,f)));
}
export function qwen4BundledLoopPath(root=process.env.POLYSTRATA_QWEN4_DFLASH2_DIR) {
 return qwen4LoopPackageReady(root)?join(root,LOOP_FILE):null;
}
