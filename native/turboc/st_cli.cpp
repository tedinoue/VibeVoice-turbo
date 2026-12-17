// st_cli DIR: every tensor of a checkpoint directory as "name dtype shape sum weighted_sum" (see vvt::checksum).
#include "vv_safetensors.hpp"
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: st_cli CHECKPOINT_DIR\n"); return 2; }
    try {
        vvt::Checkpoint c; c.open(argv[1]);
        for (auto& kv : c.all()) {
            auto s = vvt::checksum(kv.second.data, kv.second.nbytes); std::string sh;
            for (size_t i = 0; i < kv.second.shape.size(); ++i) sh += (i ? "x" : "") + std::to_string(kv.second.shape[i]);
            printf("%s %s %s %llu %llu\n", kv.first.c_str(), kv.second.dtype.c_str(), sh.empty() ? "scalar" : sh.c_str(), (unsigned long long)s.first, (unsigned long long)s.second);
        }
    } catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
