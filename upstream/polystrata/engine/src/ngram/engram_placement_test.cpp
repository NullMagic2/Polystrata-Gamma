// Linux, CPU-only. Verify both issue paths at the exact RAM/SSD boundary.
#include "strata/ngram/ple_reader.hpp"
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
    std::remove(path.c_str());
    std::puts("RAM/SSD placement, byte parity and reader reopening passed");
}
