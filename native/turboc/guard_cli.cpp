// guard_cli: the guards of vv_guard.hpp on files, for tests (CPU only).
//   guard_cli scan X.wav [--guards a,b,..] [--back S] [--floor L1,L2]     issues of a finished take, as vv_rollback.scan()
//   guard_cli db X.wav H                                                  the level of every whole H-sample frame, as hex doubles
//   guard_cli limits [--margin DB] [--lead strict|off|DB] [--fixed] V.wav ...   floor_limits() and lead_limits() of reference clips
// Build: g++ -O2 -std=c++17 -ffp-contract=off guard_cli.cpp -o guard_cli
#include "vv_guard.hpp"
#include "vv_wav.hpp"
#include <cstring>
#include <sstream>

static std::vector<float> load24k(const std::string& p) {
    vv::Wav w = vv::read_wav(p);
    if (w.rate != 24000) throw std::runtime_error("guard_cli: " + p + " is " + std::to_string(w.rate) + " Hz; 24000 Hz only");
    return w.x;
}
int main(int argc, char** argv) {
    try {
        if (argc < 3) { fprintf(stderr, "usage: guard_cli scan|db|limits ...\n"); return 2; }
        const std::string cmd = argv[1];
        if (cmd == "scan") {
            vvg::Watch w; std::string path;
            for (int i = 2; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "--guards" && i + 1 < argc) { w.guards.clear(); std::stringstream ss(argv[++i]); std::string g; while (std::getline(ss, g, ',')) if (!g.empty()) w.guards.insert(g); }
                else if (a == "--back" && i + 1 < argc) w.BACK = atof(argv[++i]);
                else if (a == "--floor" && i + 1 < argc) { double l1, l2; if (sscanf(argv[++i], "%lf,%lf", &l1, &l2) != 2) throw std::runtime_error("guard_cli: --floor L1,L2"); w.FLOOR1 = l1; w.FLOOR2 = l2; w.floor.limit_db[0] = l1; w.floor.limit_db[1] = l2; }
                else if (a == "--log") w.log = [](const std::string& m) { fprintf(stderr, "%s\n", m.c_str()); };
                else path = a;
            }
            for (auto& g : w.guards) if (g != "floor" && g != "lowband" && g != "deadair" && g != "music" && g != "lead" && g != "speech" && g != "click" && g != "dropout" && g != "endcliff") throw std::runtime_error("guard_cli: no such guard here: " + g);
            const std::vector<float> x = load24k(path);
            const std::vector<vvg::Issue> is = vvg::scan(x, w);
            printf("[");
            for (size_t i = 0; i < is.size(); ++i) printf("%s{\"t0\": %.17g, \"t1\": %.17g, \"rule\": %s, \"fixed\": false}", i ? ", " : "", is[i].t0, is[i].t1, vvg::json_str(is[i].rule).c_str());
            printf("]\n");
        } else if (cmd == "db") {
            if (argc < 4) throw std::runtime_error("guard_cli db X.wav H");
            const std::vector<float> x = load24k(argv[2]); const int h = atoi(argv[3]); std::vector<double> tmp;
            for (size_t i = 0; (i + 1) * h <= x.size(); ++i) printf("%a\n", vvg::level_db(&x[i * h], h, tmp));
        } else if (cmd == "limits") {
            std::vector<vvg::Voice> vs; double margin = 5.0; std::string lead = "8"; bool on = true;
            for (int i = 2; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "--margin" && i + 1 < argc) margin = atof(argv[++i]);
                else if (a == "--lead" && i + 1 < argc) lead = argv[++i];
                else if (a == "--fixed") on = false;
                else { vvg::Voice v; const size_t p = a.rfind('/'); v.name = p == std::string::npos ? a : a.substr(p + 1); v.x = load24k(a); vs.push_back(v); }
            }
            printf("{\"floor\": %s, \"lead\": %s}\n", vvg::floor_limits(vs, on, margin).json().c_str(), vvg::lead_limits(vs, lead).json().c_str());
        } else throw std::runtime_error("guard_cli: unknown command " + cmd);
        return 0;
    } catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
