// SPDX-License-Identifier: MIT
// ast_cli.cu: standalone parity & timing CLI for vv_ast.cuh (chunk G5 done-test).
// Usage: ast_cli <ast_model_dir> <in1.f32> [in2.f32 ...] [--dump-prefix PREFIX] [--bench N]
#include "vv_ast.cuh"
#include <chrono>
#include <cstdio>
#include <vector>

static std::vector<float> read_f32(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<float> v((size_t)sz / sizeof(float));
    if (fread(v.data(), sizeof(float), v.size(), f) != v.size()) { fclose(f); throw std::runtime_error("short read " + path); }
    fclose(f);
    return v;
}

static void write_f32(const std::string& path, const std::vector<float>& v) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    fwrite(v.data(), sizeof(float), v.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: ast_cli <ast_dir> <f32_files...> [--dump PREFIX] [--bench N]\n"); return 2; }
    std::string ast_dir = argv[1], dump_prefix;
    int bench = 0;
    std::vector<std::string> files;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump_prefix = argv[++i];
        else if (a == "--bench" && i + 1 < argc) bench = std::stoi(argv[++i]);
        else files.push_back(a);
    }
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }
    vva::AstEngine eng;
    auto t0 = std::chrono::steady_clock::now();
    eng.load(ast_dir, blas);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "loaded in %.1f ms\n", load_ms);

    for (size_t idx = 0; idx < files.size(); ++idx) {
        auto x = read_f32(files[idx]);
        std::vector<float> spec, y16;
        auto s0 = std::chrono::steady_clock::now();
        double sc = eng.score(x.data(), (int)x.size(), (!dump_prefix.empty() && idx == 0) ? &spec : nullptr,
                              (!dump_prefix.empty() && idx == 0) ? &y16 : nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        printf("%s\t%.8f\t%.2f\n", files[idx].c_str(), sc, ms);
        if (!dump_prefix.empty() && idx == 0) {
            write_f32(dump_prefix + ".y16.f32", y16);
            write_f32(dump_prefix + ".spec.f32", spec);
        }
        if (bench > 0 && idx == 0) {
            for (int r = 0; r < 3; ++r) eng.score(x.data(), (int)x.size());
            std::vector<double> ts;
            for (int r = 0; r < bench; ++r) {
                auto b0 = std::chrono::steady_clock::now();
                eng.score(x.data(), (int)x.size());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count());
            }
            std::sort(ts.begin(), ts.end());
            fprintf(stderr, "bench n=%d: median=%.2f ms, min=%.2f ms\n", bench, ts[ts.size() / 2], ts[0]);
        }
    }
    cublasDestroy(blas);
    return 0;
}
