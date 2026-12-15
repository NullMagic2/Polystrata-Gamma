/* PolyStrata Linux AMD memory accounting guard. MIT license.
 * Some packaged HIP runtimes report only this process's allocations. Bound their
 * free-memory reading by the kernel's card-wide counter before cache sizing.
 * No model math, allocation, or user reserve is changed. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>

#ifndef POLYSTRATA_SYSFS_ROOT
#define POLYSTRATA_SYSFS_ROOT "/sys/bus/pci/devices"
#endif

typedef int (*info_fn)(size_t *, size_t *);
typedef int (*device_fn)(int *);
typedef int (*pci_fn)(char *, int, int);
static info_fn real_info;
static device_fn get_device;
static pci_fn get_pci;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static void bind_runtime(void) {
    real_info = (info_fn)dlsym(RTLD_NEXT, "hipMemGetInfo");
    get_device = (device_fn)dlsym(RTLD_NEXT, "hipGetDevice");
    get_pci = (pci_fn)dlsym(RTLD_NEXT, "hipDeviceGetPCIBusId");
}
static int counter(const char *pci, const char *name, uint64_t *value) {
    char path[160];
    snprintf(path, sizeof path, POLYSTRATA_SYSFS_ROOT "/%s/mem_info_vram_%s", pci, name);
    FILE *file = fopen(path, "r");
    if (!file) return 0;
    unsigned long long n = 0;
    int ok = fscanf(file, "%llu", &n) == 1;
    fclose(file);
    if (ok) *value = (uint64_t)n;
    return ok;
}
int hipMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    pthread_once(&once, bind_runtime);
    if (!real_info) return 801; /* hipErrorNotSupported; never invent a free value. */
    int result = real_info(free_bytes, total_bytes);
    if (result || !free_bytes || !total_bytes || !get_device || !get_pci) return result;
    int device = 0;
    char raw[64], pci[32];
    unsigned domain, bus, slot, function;
    if (get_device(&device) || get_pci(raw, sizeof raw, device) ||
        sscanf(raw, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4 ||
        domain > 0xffff || bus > 0xff || slot > 0x1f || function > 7) return result;
    snprintf(pci, sizeof pci, "%04x:%02x:%02x.%x", domain, bus, slot, function);
    uint64_t total, used;
    if (!counter(pci, "total", &total) || !counter(pci, "used", &used) || !total) return result;
    /* Shared-memory APUs can expose only a BIOS carve-out in this counter. */
    if (total < *total_bytes / 2) return result;
    uint64_t available = used < total ? total - used : 0;
    if ((uint64_t)*free_bytes < available) available = (uint64_t)*free_bytes;
    /* Qwen4 and Flash-Next Loop HIP graph warm-up allocates after automatic
     * cache sizing. Subtract that workspace from the stricter of card-wide free
     * VRAM and the runtime's own free reading (e.g. Slate's desktop reserve). */
    const char *workspace = getenv("POLYSTRATA_HIP_WORKSPACE_MIB");
    if (workspace && workspace[0]) {
        char *end;
        unsigned long long mib = strtoull(workspace, &end, 10);
        if (*end == '\0' && workspace[0] != '-' && mib <= 65536) {
            uint64_t bytes = (uint64_t)mib << 20;
            available = available > bytes ? available - bytes : 0;
        }
    }
    *free_bytes = (size_t)available;
    return result;
}
