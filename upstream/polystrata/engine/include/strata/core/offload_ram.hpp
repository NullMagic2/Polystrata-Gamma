#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::offload {
inline constexpr const char* limit_error =
    "Offload RAM limit reached. Choose more Engram on SSD or a shorter context.";
inline constexpr uint64_t MiB = 1ull << 20;

// MemAvailable includes reclaimable pages. Deduct the reserve only once,
// without double-counting allocations already reflected in MemAvailable.
struct Memory {
    uint64_t total, available, keep, requested;
    uint64_t room() const {
        const uint64_t floor = std::max(keep, total / 10 + uint64_t(total % 10 != 0));
        return available > floor ? available - floor : 0;
    }
    uint64_t budget() const {
        const uint64_t cap = total - total / 10 - uint64_t(total % 10 != 0);
        return requested ? std::min(cap, requested) : (total / 5) * 2;
    }
};

inline uint64_t mib_setting(const char* key) {
    const char* value = std::getenv(key);
    if (!value) return 0;
    char* end = nullptr;
    const auto mib = std::strtoull(value, &end, 10);
    if (end == value || *end || mib > (UINT64_MAX >> 20)) throw std::runtime_error("Invalid offload size");
    return mib << 20;
}
inline Memory memory() {
    Memory m{UINT64_MAX,UINT64_MAX,0,0};
#if defined(__linux__)
    std::ifstream mem("/proc/meminfo");
    std::string field, unit;
    uint64_t n;
    m.total = m.available = 0;
    while (mem >> field >> n >> unit) {
        if (field == "MemTotal:") m.total = n * 1024;
        if (field == "MemAvailable:") { m.available = n * 1024; break; }
    }
    m.keep = mib_setting("GAMMA_OFFLOAD_KEEP_MIB");
    m.requested = mib_setting("GAMMA_OFFLOAD_BUDGET_MIB");
#endif
    return m;
}

// The direct reader opens before attention allocations. Keep its prefix in
// independent row-aligned blocks so automatic placement can give RAM back
// to the KV mirror without reallocating or copying the remaining table.
struct Prefix {
    uint64_t rows = 0, block_rows = 0, width = 0;
    bool automatic = false;
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    const uint8_t* row(uint64_t i) const {
        return blocks[i / block_rows].get() + (i % block_rows) * width;
    }
    uint64_t bytes() const { return rows * width; }
    void shrink(uint64_t limit) {
        while (bytes() > limit) {
            blocks.pop_back();
            rows = blocks.size() * block_rows;
        }
    }
};

struct Pool {
    std::mutex mutex;
    std::map<void*,uint64_t> pinned;
    std::vector<Prefix*> tables;
    uint64_t used() const {
        uint64_t n = 0;
        for (const auto& allocation : pinned) n += allocation.second;
        for (auto* t : tables) n += t->bytes();
        return n;
    }
    uint64_t remaining(const Memory& m) const {
        return m.budget() - std::min(m.budget(), used());
    }
    bool prepare(uint64_t bytes, const Memory& m) {
        uint64_t left = std::min(remaining(m),m.room());
        for (auto* table : tables) {
            if (bytes <= left) break;
            if (!table->automatic) continue;
            const auto before = table->bytes();
            table->shrink(before - std::min(before, bytes-left));
            left += before - table->bytes();
        }
        return bytes <= left;
    }
};
inline Pool& pool() {
    static Pool p;
    return p;
}
inline void release(void* ptr) {
    auto& p = pool();
    std::lock_guard<std::mutex> guard(p.mutex);
    p.pinned.erase(ptr);
}
inline bool fits(uint64_t bytes) {
    auto& p = pool();
    std::lock_guard<std::mutex> guard(p.mutex);
    const Memory m = memory();
    return bytes <= std::min(m.room(), p.remaining(m));
}
}  // namespace strata::offload
