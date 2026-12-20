// Run against the patched Maya sources. No GPU or model weights required.
#include "nc_threads.h"
#include "gpu/nc_tiers.h"

#include <atomic>
#include <cassert>
#include <stdexcept>

int main() {
    cpu_set_t allowed;
    assert(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    const auto cpus = nc::numa_physical_cpus();
    for (const auto & node : cpus) {
        for (int id : node) { assert(CPU_ISSET(id, &allowed)); }
    }
    assert(nc::physical_core_count() <= CPU_COUNT(&allowed));
    assert(nc::tiers::loader_threads(16) == size_t(std::min(8, CPU_COUNT(&allowed))));
    assert(nc::tiers::loader_threads(1) == 1);

    std::vector<nc::tiers::SsdCopyJob> jobs;
    uint8_t src[16], dst[16] = {};
    for (int i = 0; i < 16; ++i) {
        src[i] = i + 1;
        jobs.push_back({dst + i, src + i, nullptr, 0, 1});
    }
    nc::tiers::run_ssd_jobs(jobs, false);
    assert(std::memcmp(src, dst, sizeof src) == 0);

    // Late workers must never claim a chunk or a callback from a different batch.
    nc::thread_pool pool(4);
    for (int i = 0; i < 2000; ++i) {
        std::atomic<int> seen[64]{};
        int n = 1 + i % 64;
        pool.parallel_for(n, [&](int64_t begin, int64_t end) {
            assert(begin >= 0 && end <= n);
            for (int64_t j = begin; j < end; ++j) { ++seen[j]; }
        }, i % 3);
        for (int j = 0; j < n; ++j) { assert(seen[j] == 1); }
    }
    nc::thread_pool workers(2, {}, 0, false);
    std::function<void(int64_t, int64_t)> fail = [](auto, auto) { throw std::runtime_error("test"); };
    workers.start(1, fail);
    try { workers.wait(); assert(false); } catch (const std::runtime_error &) {}
    std::atomic<int> done{0};
    std::function<void(int64_t, int64_t)> count = [&](auto a, auto b) { done += b - a; };
    workers.start(32, count);
    workers.wait();
    assert(done == 32);
}
