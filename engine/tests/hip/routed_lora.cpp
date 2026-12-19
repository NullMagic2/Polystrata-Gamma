// Offline test for the Flash Next HIP loader. Link the gguf_lora.cu object with
// --wrap=hip{GetDevice,SetDevice,Malloc,Free,Memcpy} and --wrap=hipblasCreate.
// Only device allocation/upload is simulated. No model weights or GPU required.
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

extern "C" {
int __wrap_hipGetDevice(int* id) { *id = 0; return 0; }
int __wrap_hipSetDevice(int) { return 0; }
int __wrap_hipMalloc(void** ptr, size_t bytes) { *ptr = std::malloc(bytes); return *ptr ? 0 : 1; }
int __wrap_hipFree(void* ptr) { std::free(ptr); return 0; }
int __wrap_hipMemcpy(void* dst, const void* src, size_t bytes, int) { std::memcpy(dst, src, bytes); return 0; }
int __wrap_hipblasCreate(void**) { return 1; }
}

int main(int argc, char** argv) {
    using namespace strata::kernels;
    assert(argc == 2);  // temporary fixture path
    std::ofstream file(argv[1], std::ios::binary);
    auto put = [&](auto value) { file.write(reinterpret_cast<const char*>(&value), sizeof value); };
    auto text = [&](std::string s) { put(uint64_t(s.size())); file << s; };
    file << "GGUF";
    put(3u); put(uint64_t(2)); put(uint64_t(1));
    text("adapter.lora.alpha"); put(6u); put(4.0f);
    for (int i = 0; i < 2; ++i) {
        text(i ? "blk.2.ffn_down_exps.weight.lora_b" : "blk.2.ffn_down_exps.weight.lora_a");
        put(3u); put(uint64_t(2)); put(uint64_t(2)); put(uint64_t(2));
        put(0u); put(uint64_t(i * 32));
    }
    while (file.tellp() % 32) file.put(0);
    for (float v : {1,0,0,1, 1,2,3,4, 1,0,0,1, 5,6,7,8}) put(v);
    file.close();

    strata::core::ModelGeometry g;
    g.n_embd = g.n_expert = g.n_ff = 2;
    std::string summary, err;
    assert(gguf_lora_load(argv[1], 0.25f, g, summary, err));
    const auto& a = gguf_lora();
    assert(a.pair_count == 1 && !a.routed(1).present() && !a.routed(2).expert(2).present());
    cpu::ExpertJobMulti job;
    float hidden[2][cpu::FF] = {{1, 0}, {0, 1}};
    float out[2][2] = {{1, 1}, {1, 1}};
    job.nt = 2;
    job.out[0] = out[0]; job.out[1] = out[1];
    job.down_lora = a.routed(2).expert(1);
    job.add_down_lora(hidden);
    // scale * alpha / rank = 0.5. Each row starts with the base expert's output.
    assert(out[0][0] == 12.5f && out[0][1] == 16.5f);
    assert(out[1][0] == 18.f && out[1][1] == 24.f);
    assert(gguf_lora_load(argv[1], 0.f, g, summary, err) && !a.loaded());
    assert(!a.routed(2).present());
    g.n_expert = 3;
    assert(!gguf_lora_load(argv[1], 1.f, g, summary, err) && !a.loaded());
    assert(err.find("expected 3 experts") != std::string::npos);
}
