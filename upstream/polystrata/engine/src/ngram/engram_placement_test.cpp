// Linux, CPU-only. Verify both issue paths at the exact RAM/SSD boundary.
#include "strata/ngram/ple_reader.hpp"
#include "strata/core/offload_ram.hpp"
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <vector>
#include <unistd.h>

int main(int argc, char** argv) {
    assert(argc == 2);
    const auto path = std::string(argv[1]) + "/engram-" + std::to_string(getpid());
    constexpr unsigned rows = 4099;
    for (unsigned width : {72,90}) {
        std::vector<unsigned char> data(4096 + rows*width);
        for (size_t i=0; i<data.size(); ++i) data[i] = i%251;
        std::ofstream(path, std::ios::binary).write((char*)data.data(),data.size());
        strata::ngram::PleReader reader;
        for (bool worker : {false,true}) for (unsigned bytes : {0u,1u,rows*width/4,rows*width/2,rows*width*3/4,rows*width}) {
            setenv("GAMMA_ENGRAM_SSD_BYTES",std::to_string(bytes).c_str(),1);
            std::string err;
            assert(reader.open(path,4096,rows,8,0,err,worker,width));
            const unsigned split = (rows*width-bytes)/width;
            for (unsigned count : {1,128}) {
                for (unsigned row : {0u, split ? split-1 : 0u, split, rows-1}) {
                    std::vector<uint32_t> ids(count,row);
                    std::vector<uint8_t> out(count*width);
                    auto before = reader.snapshot().reads;
                    auto ticket = reader.issue(ids.data(),ids.size(),out.data());
                    assert(reader.collect(ticket,err));
                    assert((reader.snapshot().reads>before) == (row>=split && row<rows));
                    for (unsigned i=0;i<out.size();i++)
                        assert(out[i] == (row>=rows ? 0 : data[4096+row*width+i%width]));
                }
            }
            reader.close();
        }
    }
    using namespace strata::offload;
    constexpr uint64_t GiB = 1024 * MiB;
    Memory desktop{120*GiB,105*GiB,0,0};
    assert(desktop.budget() == 48*GiB);
    desktop.requested=115*GiB;
    assert(desktop.budget()==108*GiB && desktop.room()==93*GiB);
    desktop.keep=24*GiB;
    assert(desktop.room()==81*GiB);
    desktop.available=12*GiB;
    assert(desktop.room()==0);

    // Force the attention allocation to reclaim part of a three-block table.
    setenv("GAMMA_ENGRAM_SSD_BYTES","auto",1);
    setenv("GAMMA_OFFLOAD_BUDGET_MIB","40",1);
    constexpr unsigned width = 72, count = 600000;
    std::vector<uint8_t> bytes(width*count);
    for (size_t i=0;i<bytes.size();++i) bytes[i]=i%239;
    std::ofstream(path,std::ios::binary).write((char*)bytes.data(),bytes.size());
    for (bool worker : {false,true}) {
        strata::ngram::PleReader r;
        std::string err;
        assert(r.open(path,0,count,8,0,err,worker,width));
        assert(pool().used() <= 40*MiB && pool().used() > 39*MiB);
        int mock;
        assert(pool().prepare(20*MiB,memory()));
        pool().pinned.emplace(&mock,20*MiB);
        assert(pool().used() <= 40*MiB && pool().used() > 35*MiB);
        assert(!pool().prepare(21*MiB,memory()));
        release(&mock);
        assert(pool().used() == 0);
        for (uint32_t row : {0u,300000u,count-1}) {
            uint8_t out[width];
            auto ticket=r.issue(&row,1,out);
            assert(r.collect(ticket,err));
            for (unsigned i=0;i<width;i++) assert(out[i]==bytes[row*width+i]);
        }
        r.close();
        assert(pool().tables.empty());
    }
    setenv("GAMMA_ENGRAM_SSD_BYTES","0",1);
    strata::ngram::PleReader explicitReader;
    std::string error;
    bool rejected=false;
    try {explicitReader.open(path,0,count,8,0,error,true,width);}
    catch(const std::runtime_error& e) {rejected=std::string(e.what()) == limit_error;}
    assert(rejected && pool().used()==0);
    std::remove(path.c_str());
    std::puts("RAM/SSD placement, byte parity and reader reopening passed");
}
