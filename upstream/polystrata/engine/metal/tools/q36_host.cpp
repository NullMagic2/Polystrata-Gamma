// Adapt strata-q36's host driver and portable kernels to native Metal at build time
// without requiring a Python interpreter on macOS.
//
// Direct C++20 port of tools/q36_host.py: the original CUDA/HIP source stays authoritative
// for scheduling, MTP, parallel sessions and protocol.

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

static std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return s.substr(a, b - a);
}

static void replace_all(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) {
        return;
    }
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

static std::string clean_comments(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        char c = text[i];
        if (c == '"' || c == '\'') {
            char quote = c;
            out.push_back(c);
            ++i;
            while (i < n) {
                char ch = text[i];
                out.push_back(ch);
                ++i;
                if (ch == '\\' && i < n) {
                    out.push_back(text[i]);
                    ++i;
                } else if (ch == quote) {
                    break;
                }
            }
        } else if (c == '/' && i + 1 < n && text[i + 1] == '/') {
            i += 2;
            while (i < n && text[i] != '\n') {
                ++i;
            }
        } else if (c == '/' && i + 1 < n && text[i + 1] == '*') {
            i += 2;
            while (i < n) {
                if (text[i] == '*' && i + 1 < n && text[i + 1] == '/') {
                    i += 2;
                    break;
                }
                if (text[i] == '\n') {
                    out.push_back('\n');
                }
                ++i;
            }
        } else {
            out.push_back(c);
            ++i;
        }
    }
    return out;
}

static size_t find_req(const std::string& s, const std::string& needle, size_t start = 0) {
    size_t p = s.find(needle, start);
    if (p == std::string::npos) {
        throw std::runtime_error("missing expected substring: " + needle);
    }
    return p;
}

static size_t end_delim(const std::string& text, size_t start, char left = '(', char right = ')') {
    int depth = 0;
    for (size_t i = start; i < text.size(); ++i) {
        if (text[i] == left) {
            ++depth;
        }
        if (text[i] == right) {
            --depth;
            if (depth == 0) {
                return i;
            }
        }
    }
    throw std::runtime_error("unbalanced source");
}

static std::string replace_body(const std::string& text, const std::string& name, const std::string& replacement) {
    std::regex re("\\b" + name + "\\s*\\([^;{}]*\\)\\s*(?:const\\s*)?\\{");
    std::smatch m;
    if (!std::regex_search(text, m, re)) {
        throw std::runtime_error("missing host method " + name);
    }
    size_t begin = static_cast<size_t>(m.position(0) + m.length(0) - 1);
    size_t finish = end_delim(text, begin, '{', '}');
    return text.substr(0, begin + 1) + "\n" + replacement + "\n" + text.substr(finish);
}

static std::vector<std::string> split_args(const std::string& text) {
    std::vector<std::string> result;
    size_t start = 0;
    int depth = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (c == '(' || c == '<' || c == '[' || c == '{') {
            ++depth;
        }
        if (c == ')' || c == '>' || c == ']' || c == '}') {
            --depth;
        }
        if (c == ',' && depth == 0) {
            result.push_back(trim(text.substr(start, i - start)));
            start = i + 1;
        }
    }
    result.push_back(trim(text.substr(start)));
    return result;
}

static std::string metal_type(std::string t) {
    replace_all(t, "__restrict__", "");
    t = trim(t);
    t = std::regex_replace(t, std::regex("\\bint32_t\\b"), "int");
    t = std::regex_replace(t, std::regex("\\buint8_t\\b"), "uchar");
    t = std::regex_replace(t, std::regex("\\bint64_t\\b"), "long");
    t = std::regex_replace(t, std::regex("\\buint64_t\\b"), "ulong");
    replace_all(t, "unsigned long long", "ulong");
    replace_all(t, "__half", "half");
    int stars = 0;
    for (char c : t) {
        if (c == '*') {
            ++stars;
        }
    }
    if (stars == 2) {
        return "device ulong*";
    }
    if (stars > 0) {
        t = "device " + t;
    }
    return t;
}

static bool is_word_or_star(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '*';
}

static std::string rewrite_pointer_decls(const std::string& code) {
    static const std::regex ptr_re(
        "((?:const\\s+)?(?:float4|float|int32_t|uint8_t|int8_t|__half|unsigned long long)\\s*\\*\\s*(?:const\\s*\\*)?)");
    std::string out;
    out.reserve(code.size() + 256);
    size_t last = 0;
    for (std::sregex_iterator it(code.begin(), code.end(), ptr_re), end; it != end; ++it) {
        size_t pos = static_cast<size_t>(it->position(0));
        size_t len = static_cast<size_t>(it->length(0));
        if (pos > 0 && is_word_or_star(code[pos - 1])) {
            continue;
        }
        out.append(code, last, pos - last);
        std::string matched = (*it)[1].str();
        // Python's `\s*\*\s*(?:const\s*\*)?` consumes trailing spaces after `*`, while `metal_type` strips them;
        // check whether `q36_host.py` did the exact same thing (yes: `lambda m: metal_type(m[1])`).
        out.append(metal_type(matched));
        last = pos + len;
    }
    out.append(code, last, std::string::npos);
    return out;
}

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "Usage: q36_host_gen <q36_engine.cu> <out_dir>\n";
            return 1;
        }
        std::ifstream in(argv[1]);
        if (!in) {
            throw std::runtime_error(std::string("failed to open ") + argv[1]);
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        std::string src = clean_comments(ss.str());

        fs::path out_dir(argv[2]);
        fs::create_directories(out_dir);

        size_t begin = find_req(src, "__device__");
        size_t finish = find_req(src, "struct Mat {");
        std::string device = src.substr(begin, finish - begin);
        std::string host = src.substr(0, begin) + src.substr(finish);

        replace_all(host, "#include \"q36_kernels.cuh\"", "#include \"q36_launch.hpp\"");
        replace_all(host, "#include <cublas_v2.h>", "");
        replace_all(host, "cublasHandle_t blas = nullptr;", "");
        {
            size_t a = find_req(host, "        if (cublasCreate(");
            size_t b = end_delim(host, find_req(host, "{", a), '{', '}');
            host = host.substr(0, a) + host.substr(b + 1);
        }
        replace_all(
            host,
            "bool fast_k = std::getenv(\"STRATA_Q36_OLD_KERNELS\") == nullptr;",
            "bool fast_k = false;");
        for (const char* method : {"q8_small", "shared_gu", "route_group"}) {
            host = replace_body(host, method, "return false;");
        }
        host = replace_body(
            host,
            "group_entries",
            "group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);");
        host = replace_body(
            host,
            "add_rms_post",
            "xq_post=false; k_add_rms<<<T,kThreads,0,st>>>(x,y,L.post_norm,h,(int)m->g.n_embd,m->eps);");
        host = replace_body(
            host,
            "moe_end",
            "xq_ready=false; k_moe_out<<<T,kThreads,0,st>>>(x,eparts,prow,ewts,(int)m->top_k,shared,sgate,sgs,wn,hout,(int)m->g.n_embd,m->eps);");
        host = replace_body(
            host,
            "f32mm",
            "k_gemv_f32<<<dim3(rows8(n_out),T),kThreads,0,st>>>(W,xin,out,n_in,n_out);");

        {
            size_t rs_pos = find_req(host, "            RowSel rs;");
            size_t a = find_req(host, "            if (T > kGemmT) {", rs_pos);
            size_t b = end_delim(host, find_req(host, "{", a), '{', '}');
            std::string tail = trim(host.substr(b + 1));
            if (tail.rfind("else {", 0) != 0) {
                throw std::runtime_error("expected else branch after if (T > kGemmT)");
            }
            size_t c = find_req(host, "{", b + 1);
            size_t d = end_delim(host, c, '{', '}');
            host = host.substr(0, a) + host.substr(c, d - c + 1) + host.substr(d + 1);
        }
        replace_all(host, "prompt experts on MMQ (int8)", "prompt experts on native Metal quantized products");
        host = replace_body(
            host,
            "head_draft",
            "\n"
            "        int count=draft_n>0?std::min<int64_t>(draft_n,m->g.n_vocab):m->g.n_vocab;\n"
            "        quant(hn,m->g.n_embd,1,q8);\n"
            "        K::native_mmvq(m->head.type,m->head.d,q8,logits_m,m->g.n_embd,count,1,st);\n"
            "        k_argmax<<<dim3(kArgBlocks,1),kThreads,0,st>>>(logits_m,count,pick_m,amv,ami,false);\n"
            "        k_argmax<<<dim3(1,1),kThreads,0,st>>>(logits_m,kArgBlocks,pick_m,amv,ami,true);\n"
            "    ");
        replace_all(host, "dim3(128, 4)", "dim3(128, 2)");

        std::set<std::string> used;
        {
            std::regex launch_re("\\b(k_\\w+)\\s*<<<([\\s\\S]*?)>>>\\s*\\(");
            std::string rewritten;
            rewritten.reserve(host.size());
            size_t last = 0;
            for (std::sregex_iterator it(host.begin(), host.end(), launch_re), end; it != end; ++it) {
                size_t pos = static_cast<size_t>(it->position(0));
                size_t len = static_cast<size_t>(it->length(0));
                rewritten.append(host, last, pos - last);
                std::string kname = (*it)[1].str();
                used.insert(kname);
                auto parts = split_args((*it)[2].str());
                if (parts.size() != 4 || parts[2] != "0") {
                    throw std::runtime_error("unexpected kernel launch cfg for " + kname);
                }
                rewritten.append("launch_" + kname + "(" + parts[0] + "," + parts[1] + "," + parts[3] + ",");
                last = pos + len;
            }
            rewritten.append(host, last, std::string::npos);
            host.swap(rewritten);
        }

        if (host.find("<<<") != std::string::npos ||
            host.find("q36k::") != std::string::npos ||
            host.find("cublas") != std::string::npos) {
            throw std::runtime_error("unadapted CUDA host operation remaining in q36_host.cpp");
        }

        std::vector<std::tuple<std::string, std::string, std::string>> kernels;
        std::set<std::string> found_names;
        {
            std::regex kre("__global__\\s+void\\s+(?:__launch_bounds__\\(\\d+\\)\\s*)?(k_\\w+)\\s*\\(");
            for (std::sregex_iterator it(device.begin(), device.end(), kre), end; it != end; ++it) {
                std::string kname = (*it)[1].str();
                size_t a = static_cast<size_t>(it->position(0) + it->length(0) - 1);
                size_t b = end_delim(device, a, '(', ')');
                size_t c = find_req(device, "{", b);
                size_t d = end_delim(device, c, '{', '}');
                if (used.count(kname)) {
                    kernels.emplace_back(kname, device.substr(a + 1, b - a - 1), device.substr(c + 1, d - c - 1));
                    found_names.insert(kname);
                }
            }
        }
        if (found_names != used) {
            throw std::runtime_error("missing kernel definitions for used q36 kernels");
        }

        size_t rs_start = find_req(device, "struct RowSel {");
        size_t rs_end = find_req(device, "};", rs_start) + 2;
        std::string rowsel = device.substr(rs_start, rs_end - rs_start);

        std::string constants;
        {
            std::istringstream ls(device);
            std::string line;
            std::regex cre("^constexpr int k(?:ArgBlocks|GdnColGroups) = .*?;");
            while (std::getline(ls, line)) {
                std::smatch m;
                if (std::regex_search(line, m, cre)) {
                    if (!constants.empty()) {
                        constants.push_back('\n');
                    }
                    constants.append(m[0].str());
                }
            }
        }

        std::vector<std::string> header = {
            "#pragma once",
            "#include \"q36_runtime.hpp\"",
            constants,
            rowsel,
            "inline unsigned rows8(int n){return unsigned((n+7)/8);}",
            "inline unsigned grid1(int64_t n,int b=256){return unsigned((n+b-1)/b);}",
        };

        std::string shader_consts = constants;
        replace_all(shader_consts, "constexpr", "constant");
        std::vector<std::string> shader = {
            "#include <metal_stdlib>",
            "using namespace metal;",
            "constant int kThreads=256,kChunkCells=256,kConvTile=16;",
            shader_consts,
            "struct RowSel {device const int* cell;device const int* slot;device const int* delta;device ulong* kc;device ulong* vc;device ulong* ksc;device ulong* vsc;};",
            "\n"
            "inline float silu(float x){return x/(1+exp(-x));}\n"
            "inline float sigm(float x){return 1/(1+exp(-x));}\n"
            "inline float softplus(float x){return x>20?x:log(1+exp(x));}\n"
            "inline float block_sum(float v,threadgroup float* sh,uint3 tid,uint3 size){\n"
            " sh[tid.x]=v;threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            " for(uint s=size.x/2;s;s>>=1){if(tid.x<s)sh[tid.x]+=sh[tid.x+s];threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
            " float r=sh[0];threadgroup_barrier(mem_flags::mem_threadgroup);return r;}\n"
            "inline float block_max(float v,threadgroup float* sh,uint3 tid,uint3 size){\n"
            " sh[tid.x]=v;threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            " for(uint s=size.x/2;s;s>>=1){if(tid.x<s)sh[tid.x]=max(sh[tid.x],sh[tid.x+s]);threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
            " float r=sh[0];threadgroup_barrier(mem_flags::mem_threadgroup);return r;}\n"
            "inline void fwht256_row(threadgroup float* b,uint3 tid){\n"
            " for(int h=1;h<256;h<<=1){threadgroup_barrier(mem_flags::mem_threadgroup);const int i=int(tid.x);\n"
            "  if((i&h)==0){const float a=b[i],c=b[i+h];b[i]=a+c;b[i+h]=a-c;}}\n"
            " threadgroup_barrier(mem_flags::mem_threadgroup);b[tid.x]*=0.0625f;threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
            "inline int atomicAdd(threadgroup int* p,int v){return atomic_fetch_add_explicit((threadgroup atomic_int*)p,v,memory_order_relaxed);}\n"
            "inline int atomicAdd(device int* p,int v){return atomic_fetch_add_explicit((device atomic_int*)p,v,memory_order_relaxed);}\n",
        };

        std::regex arg_name_re("(\\w+)\\s*$");
        std::regex shfl_down_re("__shfl_down_sync\\(0xffffffffu,\\s*([^,]+),\\s*([^,)]+)\\)");
        std::regex fwht_re("\\bfwht256_row\\((\\w+)\\)");
        std::regex shfl_xor_re("__shfl_xor_sync\\(0xffffffffu,\\s*([^,]+),\\s*([^,)]+)(?:,\\s*32)?\\)");
        std::regex bsum_re("\\b(block_sum|block_max)\\(([^,]+),\\s*sh\\)");

        for (auto& [name, signature, code_orig] : kernels) {
            std::string code = code_orig;
            if (name == "k_gdn_seq") {
                replace_all(code, "RG = 4, RPG = 32", "RG = 2, RPG = 64");
                replace_all(code, " + red_kv[2][col] + red_kv[3][col]", "");
                replace_all(code, " + red_o[2][col] + red_o[3][col]", "");
            }
            auto args = split_args(signature);
            std::string fields_joined;
            std::string names_joined;
            std::string shader_fields;
            std::string unpack_lines;
            std::vector<std::string> types;
            std::vector<std::string> names;

            for (size_t idx = 0; idx < args.size(); ++idx) {
                std::string bare = args[idx];
                size_t eq = bare.find('=');
                if (eq != std::string::npos) {
                    bare = bare.substr(0, eq);
                }
                bare = trim(bare);
                std::smatch m;
                if (!std::regex_search(bare, m, arg_name_re)) {
                    throw std::runtime_error("cannot parse argument: " + bare);
                }
                std::string aname = m[1].str();
                std::string atype = trim(bare.substr(0, static_cast<size_t>(m.position(0))));
                types.push_back(atype);
                names.push_back(aname);
                fields_joined += bare + ";";
                if (idx > 0) {
                    names_joined += ",";
                }
                names_joined += aname;
                std::string mt = metal_type(atype);
                shader_fields += mt + " " + aname + ";";
                unpack_lines += mt + " " + aname + "=a." + aname + ";\n";
            }

            header.push_back(
                "inline void launch_" + name + "(dim3 grid,dim3 block,void* stream," + signature + ") {\n"
                "struct Args {" + fields_joined + "};\n"
                "Args a{" + names_joined + "};\n"
                "q36_dispatch(\"" + name + "\",a,grid,block,stream);\n}");
            shader.push_back("struct Args_" + name + " {" + shader_fields + "};");

            code = std::regex_replace(code, std::regex("\\bhalf\\b"), "rot_half");
            replace_all(code, "unsigned long long", "ulong");
            replace_all(code, "int64_t", "long");
            replace_all(code, "sincosf(theta, &sn, &cs);", "sn=sin(theta);cs=cos(theta);");
            const std::pair<const char*, const char*> tables[] = {
                {"rs.kc", "rs.slot[t]"},
                {"rs.vc", "rs.slot[t]"},
                {"rs.ksc", "rs.slot[t]"},
                {"rs.vsc", "rs.slot[t]"},
                {"hist_tab", "slot_rows[g]"},
                {"state_tab", "slot_rows[g]"},
            };
            for (auto& [tab, idx_expr] : tables) {
                std::string lhs = std::string(tab) + "[" + idx_expr + "]";
                replace_all(code, lhs, "reinterpret_cast<device float*>(" + lhs + ")");
            }
            replace_all(code, "__shared__ const float* pk[16];", "device const float* threadgroup pk[16];");
            replace_all(code, "__shared__", "threadgroup");
            replace_all(code, "__restrict__", "");
            code = rewrite_pointer_decls(code);
            replace_all(code, "threadgroup device const float* threadgroup", "device const float* threadgroup");
            replace_all(code, "device device ", "device ");

            const std::pair<const char*, const char*> builtins[] = {
                {"__syncthreads()", "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)"},
                {"__float2half_rn", "half"},
                {"__float2half", "half"},
                {"__half2float", "float"},
                {"__expf", "exp"},
                {"expf", "exp"},
                {"rsqrtf", "rsqrt"},
                {"fmaf", "fma"},
                {"fmaxf", "max"},
                {"fminf", "min"},
                {"powf", "pow"},
                {"sqrtf", "sqrt"},
                {"sinf", "sin"},
                {"cosf", "cos"},
                {"fabsf", "abs"},
                {"__half", "half"},
                {"int32_t", "int"},
                {"uint8_t", "uchar"},
            };
            for (auto& [old_s, new_s] : builtins) {
                replace_all(code, old_s, new_s);
            }
            replace_all(code, "__float2int_rn(", "(int)rint(");
            code = std::regex_replace(code, shfl_down_re, "simd_shuffle_down($1,$2)");
            code = std::regex_replace(code, fwht_re, "fwht256_row($1,threadIdx)");
            code = std::regex_replace(code, shfl_xor_re, "simd_shuffle_xor($1,$2)");

            size_t ldg_pos;
            while ((ldg_pos = code.find("__ldg(")) != std::string::npos) {
                size_t b = ldg_pos + 5;
                size_t c = end_delim(code, b, '(', ')');
                code = code.substr(0, ldg_pos) + "(*(" + code.substr(b + 1, c - b - 1) + "))" + code.substr(c + 1);
            }
            code = std::regex_replace(code, bsum_re, "$1($2,sh,threadIdx,blockDim)");
            shader.push_back(
                "kernel void " + name +
                "(constant Args_" + name + "& a [[buffer(0)]],uint3 blockIdx [[threadgroup_position_in_grid]], "
                "uint3 threadIdx [[thread_position_in_threadgroup]],uint3 blockDim [[threads_per_threadgroup]],"
                "uint3 gridDim [[threadgroups_per_grid]]){\n" +
                unpack_lines + code + "\n}");
        }

        auto write_lines = [](const fs::path& p, const std::vector<std::string>& lines) {
            std::ofstream f(p, std::ios::out | std::ios::trunc);
            if (!f) {
                throw std::runtime_error("failed to write " + p.string());
            }
            for (size_t i = 0; i < lines.size(); ++i) {
                if (i > 0) {
                    f << '\n';
                }
                f << lines[i];
            }
        };

        write_lines(out_dir / "q36_launch.hpp", header);
        write_lines(out_dir / "q36.metal", shader);
        {
            std::ofstream f(out_dir / "q36_host.cpp", std::ios::out | std::ios::trunc);
            if (!f) {
                throw std::runtime_error("failed to write q36_host.cpp");
            }
            f << host;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "q36_host_gen error: " << e.what() << "\n";
        return 1;
    }
}
