import { fromLegacy, normalize, recommend, rows, savedRoles, type Roles } from './gpu-roles';
import type { NativeState } from './native';

type Hardware = NativeState['hardware'];

// Match the launcher's Slate policy. The ordinary driver field still says
// "amdgpu" on Slate, and a helper card does not own the memory budget.
export function driverManagesMemory(hardware: Hardware | undefined, roles: Roles) {
    return hardware?.gpus?.some(card => card.usable !== false && roles[card.index] === 'main'
        && card.reservation_driver === 'slate_xtx_7900') ?? false;
}

// Settings and first-run setup can open without the Models screen mounted.
export function driverForModel(native: NativeState | null, model?: string, selection?: Roles | null) {
    const hardware = native?.hardware;
    if (!hardware?.gpus?.length) return false;
    const cards = rows(hardware.gpus, hardware.engine_vendor);
    const current = native?.instances.find(i => i.status === 'ready'
        && (model ? i.model === model : i.id === native.defaultId));
    const installed = native?.installed?.models.find(m => m.model === (model || current?.model));
    const chosen = selection ? normalize(selection, cards)
        : current?.gpus.length ? fromLegacy(current.gpus, cards, 'as_given')
        : savedRoles(installed?.gpuRoles, cards);
    const roles = cards.length > 1 && chosen ? chosen : recommend(cards, hardware.engine_vendor).roles;
    return driverManagesMemory(hardware, roles);
}
