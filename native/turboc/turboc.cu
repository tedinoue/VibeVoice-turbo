// SPDX-License-Identifier: MIT
// turboc.cu: VibeVoice-TurboC-1, a standalone renderer. A script and one voice clip per speaker in, a wav out, on one GPU,
// with no Python and no PyTorch: the checkpoint is read straight from its .safetensors files.
//
//   turboc --model DIR --tokenizer DIR (--script FILE | --text "Speaker 1: ...") --voice A.wav [--voice B.wav ...] --out OUT.wav
//          [--seed 1234] [--cfg 1.3] [--steps 7] [--temperature 0.8] [--top-p 0.95] [--greedy] [--max-times 4]
//          [--no-tail-hold] [--dump DIR] [--quiet] [--force-tokens FILE --force-latents FILE]
//   turboc serve --model DIR --tokenizer DIR --voices-dir DIR --out-dir DIR [--in-dir DIR] [--host 127.0.0.1] [--port 8000]
//          the resident engine: the model is loaded once and each render is an HTTP call (POST /render, GET /health; see
//          "resident mode" below). A render through it is the same computation as the one-shot program's.
//
// What it computes is upstream VibeVoice's generate() for one script (batch 1) with VibeVoice-turbo's changes that are not
// guards: the merged positive/negative language-model step, the diffusion solver folded into coefficients, per-job random
// streams (one seed, one take), the token head on the valid tokens only, each voice encoded alone at its own length, and the
// tail hold. With --guards live it is TurboC-2: vv_rollback's guards at batch 1 (vv_guard.hpp), and with --heal its heal, in
// place. Not here yet: the AST music guard.
// The engine is native/vvnative.cu (the same kernels the in-process library runs under PyTorch for the parity tests),
// compiled into this program. The random streams reproduce torch's CUDA generator, so for one seed this program and the
// Python renderer draw the same numbers.
//   DIR (model): a VibeVoice snapshot directory (config.json and the model-*.safetensors files), bf16 weights.
//   DIR (tokenizer): the Qwen2.5 tokenizer files (vocab.json, merges.txt, tokenizer_config.json).
//   Voice clips: wav, 24 kHz (any channel count, integer PCM or float); speaker N of the script takes the N-th --voice.
//   --dump DIR writes what the run computed (prompt, voice features, embeddings, per-step logits and tokens, latents, audio)
//   for comparison with the Python renderer. --force-tokens / --force-latents are the test's teacher forcing: every step
//   still computes its own logits, token and latent (and dumps them), but the loop then continues from the token and the
//   latent in the files (another renderer's take), so each step can be compared with that renderer on the same history.
#include "../vvnative.cu"
#include "vv_safetensors.hpp"
#include "vv_wav.hpp"
#include "vv_guard.hpp"
#include "vv_ast.cuh"
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <ctime>
#include <map>
#include <memory>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

namespace {

// An EngineError is the program's or the GPU's failure; any other std::runtime_error is something wrong with the request.
struct EngineError : std::runtime_error { using std::runtime_error::runtime_error; };
struct NoAudio : std::runtime_error { using std::runtime_error::runtime_error; };
void ok(int rc, const char* what) { if (rc) throw EngineError(std::string("turboc: ") + what + " failed (" + std::to_string(rc) + ")"); }
void cu(cudaError_t e, const char* what) { if (e != cudaSuccess) throw EngineError(std::string("turboc: ") + what + ": " + cudaGetErrorString(e)); }
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline uint16_t f32_to_bf16(float f) {   // round to nearest even, as torch's .to(bfloat16)
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

template <class T> T* dalloc(size_t n, const char* what) { T* p = nullptr; cu(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), what); return p; }
// A GPU buffer the engine keeps between renders and grows when a job needs more.
template <class T> struct Buf {
    T* p = nullptr; size_t n = 0;
    T* need(size_t k, const char* what) { if (k > n) { if (p) cu(cudaFree(p), what); p = nullptr; n = 0; p = dalloc<T>(k, what); n = k; } return p; }
};

// ---- kernels of the loop's glue (the networks themselves are in vvnative.cu) ----
// A voice's latents as vv_fast.row_sample and the model make them: lat = mean + sd * z with sd = round(round(z0) * value),
// then (lat + bias) * scale, each operation rounded to bf16.
__global__ void k_voice_feats(const bf16* __restrict__ mean, const float* __restrict__ z, const float* __restrict__ z0, float value, float bias, float scale,
                              bf16* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float sd = rnd(rnd(z0[0]) * value);
    const float lat = rnd(b2f(mean[i]) + rnd(sd * rnd(z[i])));
    out[i] = f2b(rnd(lat + bias) * scale);
}
__global__ void k_to_bf16(const float* __restrict__ x, bf16* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = f2b(x[i]);
}
// latent / scale - bias, each rounded: the acoustic decoder's input.
__global__ void k_unscale(const bf16* __restrict__ x, float scale, float bias, bf16* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = f2b(rnd(b2f(x[i]) / scale) - bias);
}
__global__ void k_add(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = f2b(b2f(a[i]) + b2f(b[i]));
}

// ---- the checkpoint on the GPU: a tensor is uploaded the first time it is asked for ----
struct Weights {
    vvt::Checkpoint ck; std::map<std::string, bf16*> dev; size_t bytes = 0;
    bool has(const std::string& n) const { return ck.has(n); }
    std::vector<int64_t> shape(const std::string& n) const { return ck.get(n).shape; }
    const bf16* get(const std::string& n) {
        auto it = dev.find(n); if (it != dev.end()) return it->second;
        const vvt::Tensor& t = ck.get(n);
        if (t.dtype != "BF16") throw std::runtime_error("turboc: tensor " + n + " is " + t.dtype + ", not BF16 (this program reads bf16 checkpoints)");
        bf16* p = dalloc<bf16>(t.nbytes / 2, n.c_str());
        cu(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice), n.c_str());
        dev[n] = p; bytes += t.nbytes; return p;
    }
    const bf16* opt(const std::string& n) { return ck.has(n) ? get(n) : nullptr; }
    float scalar(const std::string& n) const {
        const vvt::Tensor& t = ck.get(n);
        if (t.dtype != "BF16" || t.nbytes != 2) throw std::runtime_error("turboc: " + n + " is not a bf16 scalar");
        uint16_t h; memcpy(&h, t.data, 2); return bf16_to_f32(h);
    }
    void drop(const std::string& prefix) {   // free what is no longer needed (the acoustic encoder, once the voices are encoded)
        for (auto it = dev.begin(); it != dev.end();) {
            if (it->first.compare(0, prefix.size(), prefix) == 0) { cudaFree(it->second); bytes -= ck.get(it->first).nbytes; it = dev.erase(it); } else ++it;
        }
    }
};

// ---- a streaming conv network (vvn_net_*) with its states ----
struct Net {
    int id = -1, T0 = 0, C0 = 0, out_len = 0, out_C = 0;
    std::vector<int> C, ctx, kind, len;             // per conv layer: state channels, context, 0 conv / 1 transposed, current state length
    std::vector<bf16*> buf[2]; bf16* base[2] = {nullptr, nullptr}; size_t total = 0; int cur = 0; bool started = false;
    struct State { bool started = false; std::vector<int> len; std::vector<uint16_t> h; };   // the streaming states, on the host
    std::vector<void*> si, so; std::vector<int> sil, sol;

    void bind(Weights& W, const std::string& pre, bool decoder, int t0, int c0, float eps) {
        T0 = t0; C0 = c0; id = vvn_net_create(T0, C0, eps);
        if (id < 0) ok(id, "vvn_net_create");
        const std::string samp = pre + (decoder ? "upsample_layers." : "downsample_layers.");
        int lastC = c0;
        for (int i = 0;; ++i) {
            const std::string s = samp + std::to_string(i) + ".0.";
            if (W.has(s + "conv.conv.weight")) {
                const auto sh = W.shape(s + "conv.conv.weight"); const int k = (int)sh[2], st = i == 0 ? 1 : k / 2;
                ok(vvn_net_add_conv(id, 0, (int)sh[1], (int)sh[0], k, st, k - st, W.get(s + "conv.conv.weight"), W.opt(s + "conv.conv.bias")), "vvn_net_add_conv");
                C.push_back((int)sh[1]); ctx.push_back(k - st); kind.push_back(0); lastC = (int)sh[0];
            } else if (W.has(s + "convtr.convtr.weight")) {
                const auto sh = W.shape(s + "convtr.convtr.weight"); const int k = (int)sh[2];
                ok(vvn_net_add_conv(id, 1, (int)sh[0], (int)sh[1], k, k / 2, k - 1, W.get(s + "convtr.convtr.weight"), W.opt(s + "convtr.convtr.bias")), "vvn_net_add_conv (transposed)");
                C.push_back((int)sh[0]); ctx.push_back(k - 1); kind.push_back(1); lastC = (int)sh[1];
            } else break;
            for (int j = 0;; ++j) {
                const std::string b = pre + "stages." + std::to_string(i) + "." + std::to_string(j) + ".";
                if (!W.has(b + "norm.weight")) break;
                const int c = (int)W.shape(b + "norm.weight")[0], k = (int)W.shape(b + "mixer.conv.conv.conv.weight")[2], ffn = (int)W.shape(b + "ffn.linear1.weight")[0];
                if (c != lastC) throw std::runtime_error("turboc: unexpected block width in " + b);
                ok(vvn_net_add_block(id, c, k, k - 1, ffn, W.get(b + "norm.weight"), W.get(b + "mixer.conv.conv.conv.weight"), W.opt(b + "mixer.conv.conv.conv.bias"), W.get(b + "gamma"),
                                     W.get(b + "ffn_norm.weight"), W.get(b + "ffn.linear1.weight"), W.opt(b + "ffn.linear1.bias"), W.get(b + "ffn.linear2.weight"), W.opt(b + "ffn.linear2.bias"),
                                     W.get(b + "ffn_gamma")), "vvn_net_add_block");
                C.push_back(c); ctx.push_back(k - 1); kind.push_back(0);
            }
        }
        if (C.empty()) throw std::runtime_error("turboc: no layers found under " + pre);
        const auto sh = W.shape(pre + "head.conv.conv.weight"); const int k = (int)sh[2];
        ok(vvn_net_add_conv(id, 0, (int)sh[1], (int)sh[0], k, 1, k - 1, W.get(pre + "head.conv.conv.weight"), W.opt(pre + "head.conv.conv.bias")), "vvn_net_add_conv (head)");
        C.push_back((int)sh[1]); ctx.push_back(k - 1); kind.push_back(0); out_C = (int)sh[0];
        out_len = vvn_net_finish(id);
        if (out_len < 0) ok(out_len, "vvn_net_finish");
        const size_t n = C.size(); len.assign(n, 0); si.resize(n); so.resize(n); sil.resize(n); sol.resize(n);
        std::vector<size_t> off(n); total = 0; for (size_t i = 0; i < n; ++i) { off[i] = total; total += (size_t)C[i] * ctx[i]; }
        for (int h = 0; h < 2; ++h) { base[h] = dalloc<bf16>(total, "conv state"); buf[h].resize(n); for (size_t i = 0; i < n; ++i) buf[h][i] = base[h] + off[i]; }
    }
    void reset() { started = false; std::fill(len.begin(), len.end(), 0); }
    // A guard's snapshot: every layer's state as it stands, and back.
    void save(State& s) const { s.started = started; s.len = len; s.h.resize(total); if (started) cu(cudaMemcpy(s.h.data(), base[cur], total * sizeof(bf16), cudaMemcpyDeviceToHost), "state save"); }
    void load(const State& s) { started = s.started; len = s.len; if (started) cu(cudaMemcpy(base[cur], s.h.data(), total * sizeof(bf16), cudaMemcpyHostToDevice), "state load"); }
    // upstream's set_to_zero at a speech_end: every state that exists becomes zeros and keeps its length
    void zero() { if (!started) return; for (size_t i = 0; i < C.size(); ++i) cu(cudaMemsetAsync(buf[cur][i], 0, (size_t)C[i] * ctx[i] * sizeof(bf16), 0), "state zero"); }
    // One call: T time steps in, t_out out. fin: the input's last chunk (a partial stride is padded with zeros); its states are not kept.
    int run(const bf16* in, int T, bool fin, bf16* out) {
        int Tl = T;   // time steps entering each layer, to size a transposed conv's growing state
        // layer input lengths follow the network; only transposed convs change it upward and their state length depends on it
        for (size_t i = 0; i < C.size(); ++i) {
            const int li = started ? len[i] : (kind[i] ? 0 : ctx[i]);
            si[i] = started ? (void*)buf[cur][i] : nullptr; sil[i] = li;
            const int lo = kind[i] ? std::min(ctx[i], li + Tl) : ctx[i];
            so[i] = fin && !kind[i] ? nullptr : (void*)buf[cur ^ 1][i]; sol[i] = lo;
            if (kind[i]) Tl *= (ctx[i] + 1) / 2;
        }
        int to = 0;
        ok(vvn_net_run_T(id, in, T, fin ? 1 : 0, out, si.data(), sil.data(), so.data(), sol.data(), &to), "vvn_net_run_T");
        if (!fin) { for (size_t i = 0; i < C.size(); ++i) len[i] = sol[i]; cur ^= 1; started = true; }
        return to;
    }
};

struct Stream {   // torch.Generator(device="cuda").manual_seed(seed), reproduced (vvn_torch_rand)
    unsigned long long seed = 0, offset = 0;
    void draw(float* dev, int n, int kind) { ok(vvn_torch_rand(dev, n, seed, offset, kind, &offset), "vvn_torch_rand"); }
};

struct Job {
    std::string script; std::vector<std::string> voices; std::string out, dump, force_tokens, force_latents;
    unsigned long long seed = 1234; float cfg = 1.3f, temperature = 0.8f, max_times = 4.0f; double top_p = 0.95; int steps = 7;
    bool greedy = false, tail_hold = true;
    // The guards (vv_guard.hpp; TurboC-2). guards: "off" (TurboC-1 exactly), "live", "dry" (detect and report only) or "replay"
    // (the test: one forced rollback at raw step force_at, force_back steps back, with the random stream restored).
    std::string guards = "off", lead_limit = "8", keep_dir, session; std::vector<std::string> guards_off = {"gap"};
    bool voice_floor = true; long force_at = -1; int force_back = 40;
    // heal (with guards live): when the watcher gives up, the take continues from its deepest retry point under a new watcher
    // (examples/serve.py's heal, in place). force_heal (with guards replay): the forced rollback heals too, stream kept (a test).
    bool heal = false, force_heal = false, ast = false;
    std::string test_break;   // tests only: leave one piece of state out of a restore ("negseg", "conv", "rng"), to show the replay test can fail
};
struct Result { int steps = 0, frames = 0, tail_held = 0, prompt_tokens = 0, voice_misses = 0, rollbacks = 0; bool finished = false, healed = false; double join_s = 0; double audio_s = 0, loop_s = 0, prefill_s = 0, voices_s = 0, total_s = 0; std::string guard; };

struct Args {
    bool serve = false, quiet = false; std::string model, tokenizer, ast_dir, script_file, text, voices_dir, out_dir, in_dir, host = "127.0.0.1"; int port = 8000; Job job;
};

void usage() {
    fprintf(stderr, "usage: turboc --model DIR --tokenizer DIR (--script FILE | --text TEXT) --voice A.wav [--voice B.wav ...] --out OUT.wav\n"
                    "              [--seed N] [--cfg 1.3] [--steps 7] [--temperature 0.8] [--top-p 0.95] [--greedy] [--max-times 4]\n"
                    "              [--no-tail-hold] [--dump DIR] [--quiet] [--force-tokens FILE --force-latents FILE]\n"
                    "              [--guards off|live|dry|replay] [--guards-off a,b] [--fixed-floor] [--lead-limit strict|off|DB]\n"
                    "              [--heal] [--ast-dir DIR] [--ast] [--keep-dir DIR] [--session PREFIX] [--force-at STEP --force-back STEPS [--force-heal]]\n"
                    "       turboc serve --model DIR --tokenizer DIR --voices-dir DIR --out-dir DIR [--ast-dir DIR] [--in-dir DIR] [--host 127.0.0.1] [--port 8000]\n");
}

Args parse(int argc, char** argv) {
    Args a; Job& j = a.job; int i = 1;
    if (argc > 1 && std::string(argv[1]) == "serve") { a.serve = true; i = 2; }
    auto bad_num = [](const std::string& k, const std::string& v) { throw std::runtime_error("turboc: invalid number for " + k + ": " + v); };
    auto p_u64 = [&](const std::string& k, const std::string& v) -> unsigned long long {
        if (v.empty() || v[0] == '-' || v[0] == '+') bad_num(k, v);
        try { size_t p = 0; auto r = std::stoull(v, &p); if (p != v.size()) bad_num(k, v); return r; } catch (...) { bad_num(k, v); return 0; }
    };
    auto p_i32 = [&](const std::string& k, const std::string& v) -> int {
        try { size_t p = 0; auto r = std::stoi(v, &p); if (p != v.size()) bad_num(k, v); return r; } catch (...) { bad_num(k, v); return 0; }
    };
    auto p_l64 = [&](const std::string& k, const std::string& v) -> long {
        try { size_t p = 0; auto r = std::stol(v, &p); if (p != v.size()) bad_num(k, v); return r; } catch (...) { bad_num(k, v); return 0; }
    };
    auto p_f32 = [&](const std::string& k, const std::string& v) -> float {
        try { size_t p = 0; auto r = std::stof(v, &p); if (p != v.size() || !std::isfinite(r)) bad_num(k, v); return r; } catch (...) { bad_num(k, v); return 0.f; }
    };
    auto p_f64 = [&](const std::string& k, const std::string& v) -> double {
        try { size_t p = 0; auto r = std::stod(v, &p); if (p != v.size() || !std::isfinite(r)) bad_num(k, v); return r; } catch (...) { bad_num(k, v); return 0.0; }
    };
    for (; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("turboc: " + k + " needs a value"); return argv[++i]; };
        if (k == "--model") a.model = val(); else if (k == "--tokenizer") a.tokenizer = val(); else if (k == "--script") a.script_file = val();
        else if (k == "--text") a.text = val(); else if (k == "--voice") j.voices.push_back(val()); else if (k == "--out") j.out = val();
        else if (k == "--seed") j.seed = p_u64(k, val()); else if (k == "--cfg") j.cfg = p_f32(k, val()); else if (k == "--steps") j.steps = p_i32(k, val());
        else if (k == "--temperature") j.temperature = p_f32(k, val()); else if (k == "--top-p") j.top_p = p_f64(k, val()); else if (k == "--max-times") j.max_times = p_f32(k, val());
        else if (k == "--greedy") j.greedy = true; else if (k == "--no-tail-hold") j.tail_hold = false; else if (k == "--dump") j.dump = val(); else if (k == "--quiet") a.quiet = true;
        else if (k == "--force-tokens") j.force_tokens = val(); else if (k == "--force-latents") j.force_latents = val();
        else if (k == "--guards") j.guards = val(); else if (k == "--fixed-floor") j.voice_floor = false; else if (k == "--lead-limit") j.lead_limit = val();
        else if (k == "--guards-off") { j.guards_off.clear(); std::stringstream ss(val()); std::string g; while (std::getline(ss, g, ',')) if (!g.empty()) j.guards_off.push_back(g); }
        else if (k == "--keep-dir") j.keep_dir = val(); else if (k == "--session") j.session = val();
        else if (k == "--force-at") j.force_at = p_l64(k, val()); else if (k == "--force-back") j.force_back = p_i32(k, val());
        else if (k == "--test-break") j.test_break = val(); else if (k == "--heal") j.heal = true; else if (k == "--force-heal") j.force_heal = true;
        else if (k == "--ast-dir") a.ast_dir = val(); else if (k == "--ast") j.ast = true;
        else if (k == "--voices-dir") a.voices_dir = val(); else if (k == "--out-dir") a.out_dir = val(); else if (k == "--in-dir") a.in_dir = val();
        else if (k == "--host") a.host = val(); else if (k == "--port") a.port = p_i32(k, val());
        else throw std::runtime_error("turboc: unknown argument " + k);
    }
    if (a.model.empty() || a.tokenizer.empty()) throw std::runtime_error("turboc: --model and --tokenizer are required");
    if (a.serve) { if (a.voices_dir.empty() || a.out_dir.empty()) throw std::runtime_error("turboc serve: --voices-dir and --out-dir are required"); }
    else if (j.out.empty() || (a.script_file.empty() == a.text.empty())) throw std::runtime_error("turboc: --out and one of --script / --text are required");
    return a;
}

void check_job(const Job& j) {
    if (j.force_tokens.empty() != j.force_latents.empty()) throw std::runtime_error("turboc: --force-tokens and --force-latents go together");
    if (j.guards != "off" && j.guards != "live" && j.guards != "dry" && j.guards != "replay") throw std::runtime_error("turboc: the guards setting is off, live, dry or replay");
    if (j.guards != "off" && !j.force_tokens.empty()) throw std::runtime_error("turboc: teacher forcing and the guards exclude each other");
    for (auto& g : j.guards_off) {
        static const char* known[] = {"floor", "gap", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff", "ast"};
        bool okg = false; for (const char* k : known) okg = okg || g == k;
        if (!okg) throw std::runtime_error("turboc: no such guard: " + g);
    }
    if (j.heal && j.guards != "live") throw std::runtime_error("turboc: --heal goes with --guards live");
    if (j.force_heal && j.guards != "replay") throw std::runtime_error("turboc: --force-heal goes with --guards replay");
    if (j.guards == "replay" && (j.force_at < 1 || j.force_back < 1)) throw std::runtime_error("turboc: replay needs --force-at STEP (1 or more) and --force-back STEPS");
    if (j.steps < 1 || j.steps > 100 || !(j.temperature > 0.f) || j.temperature > 5.f || !(j.top_p > 0.0) || j.top_p > 1.0 || !(j.max_times > 0.f) || !(j.cfg > 0.f) || j.cfg > 20.f)
        throw std::runtime_error("turboc: a setting is out of range (steps 1-100, temperature (0, 5], top_p (0, 1], cfg (0, 20], max-times > 0)");
}

// Script preparation matching examples/serve.py parse() (chunk T8):
// - refuses a leading UTF-8 BOM
// - skips blank lines, # comments, and [stage direction] lines
// - joins unlabeled continuation lines to the previous turn; refuses text before any speaker label
// - validates every speaker id is in [1, voices.size()] and renumbers speakers in sorted order to 1..k with matching voices.
struct PreparedScript { std::string text; std::vector<std::string> voices; };
PreparedScript prepare_script(const std::string& raw, const std::vector<std::string>& voices) {
    if (raw.size() >= 3 && (unsigned char)raw[0] == 0xEF && (unsigned char)raw[1] == 0xBB && (unsigned char)raw[2] == 0xBF)
        throw std::runtime_error("turboc: the script starts with a UTF-8 BOM; remove it before rendering");
    auto trim = [](const std::string& s) -> std::string {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
        return s.substr(a, b - a);
    };
    auto match_speaker = [](const std::string& line, long long& id, std::string& rest) -> bool {
        if (line.size() < 8) return false;
        static const char* W = "speaker";
        for (int k = 0; k < 7; ++k) if (std::tolower((unsigned char)line[k]) != W[k]) return false;
        size_t i = 7, s0 = i;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i == s0) return false;
        size_t d0 = i; long long num = 0;
        while (i < line.size() && line[i] >= '0' && line[i] <= '9') {
            if (i - d0 < 18) num = num * 10 + (line[i] - '0');
            ++i;
        }
        if (i == d0) return false;
        const bool too_long = (i - d0 > 18);
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i >= line.size() || line[i] != ':') return false;
        if (too_long) throw std::runtime_error("turboc: a speaker number in the script is too large");
        id = num;
        rest = line.substr(i + 1);
        size_t a = 0, b = rest.size();
        while (a < b && (rest[a] == ' ' || rest[a] == '\t')) ++a;
        while (b > a && (rest[b - 1] == ' ' || rest[b - 1] == '\t')) --b;
        rest = rest.substr(a, b - a);
        return true;
    };
    std::vector<std::pair<long long, std::string>> turns;
    size_t pos = 0; int line_no = 0;
    while (pos <= raw.size()) {
        size_t nl = raw.find('\n', pos);
        std::string chunk = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
        ++line_no;
        const std::string line = trim(chunk);
        if (!line.empty() && line[0] != '#' && !(line.size() >= 2 && line.front() == '[' && line.back() == ']' && line.find(']', 1) == line.size() - 1)) {
            long long id = 0; std::string rest;
            if (match_speaker(line, id, rest)) turns.push_back({id, rest});
            else if (!turns.empty()) {
                if (!turns.back().second.empty()) turns.back().second += " ";
                turns.back().second += line;
            } else throw std::runtime_error("turboc: text before any speaker label (line " + std::to_string(line_no) + ")");
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (turns.empty()) throw std::runtime_error("turboc: no 'Speaker N: text' lines in the script");
    std::vector<long long> order;
    for (auto& t : turns) if (std::find(order.begin(), order.end(), t.first) == order.end()) order.push_back(t.first);
    std::sort(order.begin(), order.end());
    PreparedScript out;
    if (!voices.empty()) {
        for (long long id : order) {
            if (id < 1 || id > (long long)voices.size())
                throw std::runtime_error("turboc: speaker " + std::to_string(id) + " has no voice (" + std::to_string(voices.size()) + " voice clip(s) given)");
            out.voices.push_back(voices[(size_t)(id - 1)]);
        }
    }
    std::map<long long, int> renum;
    for (size_t k = 0; k < order.size(); ++k) renum[order[k]] = (int)k + 1;
    for (size_t k = 0; k < turns.size(); ++k) {
        if (k) out.text += "\n";
        out.text += "Speaker " + std::to_string(renum[turns[k].first]) + ": " + turns[k].second;
    }
    return out;
}

double jnum(const vvt::Json* o, const char* k, const char* where) {
    const vvt::Json* v = o ? o->get(k) : nullptr;
    if (!v || v->kind != vvt::Json::Num) throw std::runtime_error(std::string("turboc: config.json has no number ") + where + "." + k);
    return v->num;
}

void dump_dev(const std::string& dir, const std::string& name, const void* dev, size_t bytes) {
    if (dir.empty()) return;
    std::vector<uint8_t> h(bytes); cu(cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost), "dump copy");
    FILE* f = fopen((dir + "/" + name).c_str(), "wb"); if (!f) throw std::runtime_error("turboc: cannot write " + dir + "/" + name);
    fwrite(h.data(), 1, bytes, f); fclose(f);
}

// ---- the engine: everything that is set up once (load), and one render per call. A render keeps nothing on the GPU of its
// own: its buffers are the engine's, grown when a job needs more, and every piece of per-take state is reset at its start.
struct Engine {
    static constexpr int HOP = 3200, MAXR = 256, TAB = 16384, CH = 8;   // MAXR: prompt tokens per prefill call
    bool quiet = false, resident = false; double load_s = 0; long renders = 0;
    vvt::Tokenizer tk; Weights W;
    int H = 0, NL = 0, NH = 0, NKV = 0, NI = 0, D = 0, VAE = 0, SEM = 0, head_layers = 0, train_steps = 0, NV = 0, i_start = 0;
    float lm_eps = 0, theta = 0, tok_eps = 0, fix_std = 0, head_eps = 0, scale = 0, bias = 0;
    std::vector<int> valid; const vvt::Tensor* emb = nullptr; bf16* Wv = nullptr;
    struct Conn { const bf16 *w1, *b1, *nw, *w2, *b2; int cin; } CA{}, CS{};
    Net aenc, dec, senc; bool aenc_bound = false;
    struct Steps { vv::Solver sol; std::vector<void*> temb; }; std::map<int, Steps> steps_;
    std::vector<void*> kptr, vptr, kP, vP, kN, vN; int capP = 0, capN = 0;
    bf16 *hbuf = nullptr, *cond = nullptr, *Ecur = nullptr, *lg = nullptr, *noise_b = nullptr, *lat = nullptr, *lat_s = nullptr, *audio = nullptr, *sem = nullptr, *ea = nullptr, *es = nullptr;
    float *noise = nullptr, *ud = nullptr, *z0 = nullptr;
    Buf<bf16> b_wav, b_part, b_mean, b_feats, b_vemb, b_E; Buf<float> b_z;
    // each voice file's encoder mean, and the guards' statistics of the clip (floor and lead-in levels), by file identity
    struct VMean { std::vector<uint16_t> mean; int frames = 0; std::string name; vvg::ClipFloor gfloor; vvg::ClipLead glead; }; std::map<std::string, VMean> voices_;
    vva::AstEngine ast_;
    void load_ast(const std::string& dir) {
        if (dir.empty() || ast_.ready()) return;
        const double t0 = now();
        ast_.load(dir, g_blas);
        say("turboc: AST loaded in %.2f s\n", now() - t0);
    }

    template <class... A> void say(const char* fmt, A... x) const { if (!quiet) { fprintf(stderr, fmt, x...); fflush(stderr); } }
    const uint8_t* emb_row(int id) const { if (id < 0 || id >= emb->shape[0]) throw EngineError("turboc: token id out of range"); return emb->data + (size_t)id * H * 2; }
    void connect(const Conn& c, const bf16* x, bf16* out, int T) { ok(vvn_connector(x, out, T, c.cin, H, c.w1, c.b1, c.nw, c.w2, c.b2, 1e-6f), "vvn_connector"); }

    void load(const std::string& model, const std::string& tokenizer) {
        const double t0 = now();
        tk.load(tokenizer);
        const std::string cfg_text = vvt::slurp(model + "/config.json"); vvt::JsonParser jp(cfg_text); const vvt::Json cfg = jp.value();
        const vvt::Json *dc = cfg.get("decoder_config"), *ac = cfg.get("acoustic_tokenizer_config"), *sc = cfg.get("semantic_tokenizer_config"), *hc = cfg.get("diffusion_head_config");
        H = (int)jnum(dc, "hidden_size", "decoder_config"); NL = (int)jnum(dc, "num_hidden_layers", "decoder_config"); NH = (int)jnum(dc, "num_attention_heads", "decoder_config");
        NKV = (int)jnum(dc, "num_key_value_heads", "decoder_config"); NI = (int)jnum(dc, "intermediate_size", "decoder_config"); D = H / NH;
        lm_eps = (float)jnum(dc, "rms_norm_eps", "decoder_config"); theta = (float)jnum(dc, "rope_theta", "decoder_config");
        VAE = (int)jnum(ac, "vae_dim", "acoustic_tokenizer_config"); SEM = (int)jnum(sc, "vae_dim", "semantic_tokenizer_config");
        tok_eps = (float)jnum(ac, "layernorm_eps", "acoustic_tokenizer_config"); fix_std = (float)jnum(ac, "fix_std", "acoustic_tokenizer_config");
        head_layers = (int)jnum(hc, "head_layers", "diffusion_head_config"); train_steps = (int)jnum(hc, "ddpm_num_steps", "diffusion_head_config"); head_eps = (float)jnum(hc, "rms_norm_eps", "diffusion_head_config");
        ok(vvn_init(), "vvn_init (cuBLAS)");
        W.ck.open(model);
        const std::string M = "model.", LMp = "model.language_model.";
        scale = W.scalar(M + "speech_scaling_factor"); bias = W.scalar(M + "speech_bias_factor");
        // language model
        ok(vvn_lm_create(NL, H, NH, NKV, NI, lm_eps, MAXR), "vvn_lm_create");
        for (int i = 0; i < NL; ++i) {
            const std::string p = LMp + "layers." + std::to_string(i) + ".";
            ok(vvn_lm_set_layer(i, W.get(p + "input_layernorm.weight"), W.get(p + "self_attn.q_proj.weight"), W.opt(p + "self_attn.q_proj.bias"), W.get(p + "self_attn.k_proj.weight"),
                                W.opt(p + "self_attn.k_proj.bias"), W.get(p + "self_attn.v_proj.weight"), W.opt(p + "self_attn.v_proj.bias"), W.get(p + "self_attn.o_proj.weight"),
                                W.get(p + "post_attention_layernorm.weight"), W.get(p + "mlp.gate_proj.weight"), W.get(p + "mlp.up_proj.weight"), W.get(p + "mlp.down_proj.weight")), "vvn_lm_set_layer");
        }
        bf16 *cosT = dalloc<bf16>((size_t)TAB * D, "rope"), *sinT = dalloc<bf16>((size_t)TAB * D, "rope");
        {   // Qwen2RotaryEmbedding: inv_freq = 1 / theta^(i / D) for even i, in float32
            std::vector<float> inv(D / 2);
            for (int j = 0; j < D / 2; ++j) { const float e = (float)(2 * j) / (float)D; inv[j] = 1.0f / (float)std::pow((double)theta, (double)e); }
            ok(vvn_rope_table(cosT, sinT, TAB, D, inv.data()), "vvn_rope_table");
        }
        ok(vvn_lm_set_final(W.get(LMp + "norm.weight"), cosT, sinT, TAB), "vvn_lm_set_final");
        // the token head on the valid tokens (the head's weight is the embedding table), in ascending id order
        valid = {tk.speech_start, tk.speech_end, tk.speech_diffusion};
        if (tk.eos >= 0) valid.push_back(tk.eos);
        std::sort(valid.begin(), valid.end()); NV = (int)valid.size();
        i_start = (int)(std::find(valid.begin(), valid.end(), tk.speech_start) - valid.begin());
        emb = &W.ck.get(LMp + "embed_tokens.weight");
        if (emb->dtype != "BF16" || emb->shape.size() != 2 || emb->shape[1] != H) throw EngineError("turboc: unexpected embedding table");
        const vvt::Tensor* head = W.ck.has("lm_head.weight") ? &W.ck.get("lm_head.weight") : emb;
        if (head->dtype != "BF16" || head->shape.size() != 2 || head->shape[1] != H) throw EngineError("turboc: unexpected lm_head table");
        Wv = dalloc<bf16>((size_t)NV * H, "valid rows");
        {
            std::vector<uint8_t> h((size_t)NV * H * 2);
            for (int i = 0; i < NV; ++i) {
                if (valid[i] < 0 || valid[i] >= head->shape[0]) throw EngineError("turboc: valid token id out of range for lm_head");
                memcpy(&h[(size_t)i * H * 2], head->data + (size_t)valid[i] * H * 2, (size_t)H * 2);
            }
            cu(cudaMemcpy(Wv, h.data(), h.size(), cudaMemcpyHostToDevice), "valid rows");
        }
        // diffusion head
        const std::string HP = M + "prediction_head.";
        ok(vvn_diff_create(H, (int)W.shape(HP + "layers.0.ffn.gate_proj.weight")[0], VAE, head_layers, head_eps, 1), "vvn_diff_create");
        for (int i = 0; i < head_layers; ++i) {
            const std::string p = HP + "layers." + std::to_string(i) + ".";
            ok(vvn_diff_set_layer(i, W.get(p + "adaLN_modulation.1.weight"), W.get(p + "norm.weight"), W.get(p + "ffn.gate_proj.weight"), W.get(p + "ffn.up_proj.weight"), W.get(p + "ffn.down_proj.weight")), "vvn_diff_set_layer");
        }
        ok(vvn_diff_set_final(W.get(HP + "noisy_images_proj.weight"), W.get(HP + "cond_proj.weight"), W.get(HP + "final_layer.adaLN_modulation.1.weight"), W.get(HP + "final_layer.linear.weight")), "vvn_diff_set_final");
        W.get(HP + "t_embedder.mlp.0.weight"); W.get(HP + "t_embedder.mlp.2.weight");
        auto conn = [&](const std::string& p) { return Conn{W.get(p + "fc1.weight"), W.get(p + "fc1.bias"), W.get(p + "norm.weight"), W.get(p + "fc2.weight"), W.get(p + "fc2.bias"), (int)W.shape(p + "fc1.weight")[1]}; };
        CA = conn(M + "acoustic_connector."); CS = conn(M + "semantic_connector.");
        dec.bind(W, M + "acoustic_tokenizer.decoder.", true, 1, VAE, tok_eps);
        senc.bind(W, M + "semantic_tokenizer.encoder.", false, HOP, 1, tok_eps);
        if (dec.out_len != HOP || senc.out_len != SEM) throw EngineError("turboc: unexpected tokenizer shapes");
        if (resident) bind_aenc();   // one-shot runs bind it only if a voice has to be encoded, and free it afterwards
        hbuf = dalloc<bf16>((size_t)MAXR * H, "hidden"); cond = dalloc<bf16>((size_t)2 * H, "condition"); Ecur = dalloc<bf16>((size_t)H, "step input");
        lg = dalloc<bf16>(NV, "logits"); noise_b = dalloc<bf16>(VAE, "noise"); lat = dalloc<bf16>(VAE, "latent"); lat_s = dalloc<bf16>(VAE, "scaled latent");
        audio = dalloc<bf16>(HOP, "audio"); sem = dalloc<bf16>(SEM, "semantic"); ea = dalloc<bf16>(H, "acoustic embed"); es = dalloc<bf16>(H, "semantic embed");
        noise = dalloc<float>(VAE, "noise"); ud = dalloc<float>(1, "uniform"); z0 = dalloc<float>(1, "voice scale");
        kptr.resize(2 * NL); vptr.resize(2 * NL); kP.assign(NL, nullptr); vP.assign(NL, nullptr); kN.assign(NL, nullptr); vN.assign(NL, nullptr);
        cu(cudaDeviceSynchronize(), "load"); load_s = now() - t0;
    }
    void bind_aenc() { if (!aenc_bound) { aenc.bind(W, "model.acoustic_tokenizer.encoder.", false, CH * HOP, 1, tok_eps); aenc_bound = true; } }
    Steps& tables(int steps) {
        auto it = steps_.find(steps); if (it != steps_.end()) return it->second;
        Steps s; s.sol = vv::solver_tables(steps, train_steps); const std::string HP = "model.prediction_head.";
        for (int k = 0; k < steps; ++k) {
            bf16* t = dalloc<bf16>((size_t)2 * H, "temb");
            ok(vvn_temb(s.sol.timesteps[k], W.get(HP + "t_embedder.mlp.0.weight"), W.get(HP + "t_embedder.mlp.2.weight"), t, H, (int)W.shape(HP + "t_embedder.mlp.0.weight")[1], 2), "vvn_temb");
            s.temb.push_back(t);
        }
        return steps_[steps] = std::move(s);
    }
    // The two KV caches [1, kv heads, cap, D] per layer: made to hold `need` positions, keeping the first `keep` of what is there.
    // They grow during a take as it gets longer (in steps of 1024 positions) and stay that size for the next render.
    void slab(int side, int need, int keep) {
        std::vector<void*>& k = side ? kN : kP; std::vector<void*>& v = side ? vN : vP; int& cap = side ? capN : capP;
        if (need > cap) {
            const int c = (need + 1023) / 1024 * 1024, old = cap;
            for (int i = 0; i < NL; ++i) for (std::vector<void*>* b : {&k, &v}) {
                bf16* nb = dalloc<bf16>((size_t)NKV * c * D, "kv slab"); bf16* ob = (bf16*)(*b)[i];
                if (ob && keep > 0) for (int h = 0; h < NKV; ++h) cu(cudaMemcpy(nb + (size_t)h * c * D, ob + (size_t)h * old * D, (size_t)keep * D * sizeof(bf16), cudaMemcpyDeviceToDevice), "kv copy");
                if (ob) cu(cudaFree(ob), "kv");
                (*b)[i] = nb;
            }
            cap = c;
        }
        for (int i = 0; i < NL; ++i) { kptr[2 * i + side] = k[i]; vptr[2 * i + side] = v[i]; }
    }
    // A voice clip's encoder mean [frames, VAE] (bf16, on the host): from memory when this file was encoded before.
    const VMean& voice(const std::string& path, Result& r) {
        struct stat sb; char real[4096];
        if (!realpath(path.c_str(), real) || stat(real, &sb) != 0) throw std::runtime_error("turboc: cannot open voice clip " + path);
        const std::string key = std::string(real) + "|" + std::to_string((long long)sb.st_size) + "|" + std::to_string((long long)sb.st_mtim.tv_sec) + "." + std::to_string((long long)sb.st_mtim.tv_nsec);
        auto it = voices_.find(key); if (it != voices_.end()) return it->second;
        vv::Wav w = vv::read_wav(real);
        if (w.rate != 24000) throw std::runtime_error("turboc: " + path + " is " + std::to_string(w.rate) + " Hz; voice clips must be 24000 Hz (for example: ffmpeg -i in.wav -ar 24000 out.wav)");
        if (w.x.empty()) throw std::runtime_error("turboc: " + path + " holds no samples");
        VMean v; { const size_t sl = path.rfind('/'); v.name = sl == std::string::npos ? path : path.substr(sl + 1); }
        { const std::vector<float> nx = vvg::norm_voice(w.x); v.gfloor = vvg::clip_floor(nx); v.glead = vvg::clip_lead(nx); }   // as vv_rollback._load_voice hears the clip
        vv::db_normalize(w.x);
        const int n = (int)w.x.size(), F = (n + HOP - 1) / HOP;
        bind_aenc();
        bf16* wav = b_wav.need(n, "voice wav"); bf16* part = b_part.need(aenc.out_len, "voice latent chunk"); bf16* mean = b_mean.need((size_t)F * VAE, "voice mean");
        std::vector<uint16_t> hb(n); for (int i = 0; i < n; ++i) hb[i] = f32_to_bf16(w.x[i]);
        cu(cudaMemcpy(wav, hb.data(), (size_t)n * 2, cudaMemcpyHostToDevice), "voice upload");
        aenc.reset(); int got = 0;
        for (int o = 0; o < n; o += CH * HOP) {
            const int T = std::min(CH * HOP, n - o); const bool fin = o + T >= n;
            const int to = aenc.run(wav + o, T, fin, part);
            if (got + to > F) throw EngineError("turboc: the encoder gave more frames than expected");
            cu(cudaMemcpy(mean + (size_t)got * VAE, part, (size_t)to * VAE * sizeof(bf16), cudaMemcpyDeviceToDevice), "voice mean"); got += to;
        }
        if (got != F) throw EngineError("turboc: the encoder gave " + std::to_string(got) + " frames for " + std::to_string(n) + " samples, expected " + std::to_string(F));
        v.frames = F; v.mean.resize((size_t)F * VAE); cu(cudaMemcpy(v.mean.data(), mean, (size_t)F * VAE * 2, cudaMemcpyDeviceToHost), "voice mean");
        ++r.voice_misses;
        if (voices_.size() >= 256) voices_.clear();
        return voices_[key] = std::move(v);
    }

    Result render(const Job& a) {
        const double t_start = now(); Result res; check_job(a);
        if (!a.dump.empty()) mkdir(a.dump.c_str(), 0755);
        // ---- text first: it needs no GPU, and a refused script should fail before anything else is done
        if (a.voices.size() > 16) throw std::runtime_error("turboc: too many voice clips");
        const PreparedScript ps = prepare_script(a.script, a.voices);
        {
            vvt::Prompt probe = vvt::build_prompt(tk, ps.text, std::vector<int>(ps.voices.size(), 1));
            if ((int)ps.voices.size() < probe.n_speakers) throw std::runtime_error("turboc: the script has " + std::to_string(probe.n_speakers) + " speakers but " + std::to_string(ps.voices.size()) + " voice clips were given");
        }
        // ---- voices: each clip alone at its own length through the acoustic encoder (once per file). Copies: encoding a later
        // voice may empty the engine's table, and a guard's restart reads the means again.
        std::vector<VMean> vm; std::vector<int> frames; int fmax = 0;
        for (size_t v = 0; v < ps.voices.size(); ++v) { vm.push_back(voice(ps.voices[v], res)); frames.push_back(vm.back().frames); fmax = std::max(fmax, frames.back()); }
        vvt::Prompt prompt = vvt::build_prompt(tk, ps.text, frames);
        const int nv = (int)frames.size(), L = (int)prompt.ids.size(); res.prompt_tokens = L;
        if (L + 2 >= TAB) throw std::runtime_error("turboc: the prompt is " + std::to_string(L) + " tokens; this build handles up to " + std::to_string(TAB - 2));
        int max_steps = (int)std::min<double>((double)a.max_times * L, 65536.0 - L);
        max_steps = std::max(1, std::min(max_steps, TAB - L - 1));
        Stream rng; rng.seed = a.seed;
        size_t vtot = 0; for (int f : frames) vtot += (size_t)f;
        std::vector<int> f_tok; std::vector<uint16_t> f_lat; const bool forced = !a.force_tokens.empty();
        if (forced) {
            std::stringstream ss(vvt::slurp(a.force_tokens)); int t; while (ss >> t) f_tok.push_back(t);
            const std::string raw = vvt::slurp(a.force_latents); f_lat.resize(raw.size() / 2); memcpy(f_lat.data(), raw.data(), f_lat.size() * 2);
            max_steps = std::min<int>(max_steps, (int)f_tok.size());
        }

        // ---- the take's start: the job's noise on the voices, the prompt's embeddings, the prompt read; then all per-take state
        // is in place (both KV caches' lengths, the conv states). A guard that restarts the take from 0 calls it again with a
        // fresh stream: the reference draws the voice noise inside its prefill step, so a restart redraws it too.
        double t_voices = 0, t_setup = 0, t_prefill = 0; int nP = 0, nN = 0; bool first = true, begun = false;
        auto begin_take = [&]() {
            bf16* vemb = b_vemb.need(vtot * H, "voice embeddings");
            if (nv) {
                bf16* mean = b_mean.need((size_t)fmax * VAE, "voice mean"); bf16* feats = b_feats.need((size_t)fmax * VAE, "voice feats"); float* z = b_z.need((size_t)fmax * VAE, "voice noise");
                size_t at = 0;
                for (int v = 0; v < nv; ++v) {
                    const int F = frames[v];
                    cu(cudaMemcpy(mean, vm[v].mean.data(), (size_t)F * VAE * 2, cudaMemcpyHostToDevice), "voice mean");
                    // vv_fast.row_sample: one scale per voice, then noise over [the longest voice's frames, vae_dim]
                    rng.draw(z0, 1, 0); rng.draw(z, fmax * VAE, 0);
                    k_voice_feats<<<GRID((size_t)F * VAE)>>>(mean, z, z0, fix_std / 0.8f, bias, scale, feats, F * VAE);
                    connect(CA, feats, vemb + at * H, F); at += F;
                    if (!begun) { dump_dev(a.dump, "voice_mean_" + std::to_string(v) + ".bf16", mean, (size_t)F * VAE * 2); dump_dev(a.dump, "voice_feats_" + std::to_string(v) + ".bf16", feats, (size_t)F * VAE * 2); }
                }
            }
            if (!begun) {
                if (!resident && aenc_bound) W.drop("model.acoustic_tokenizer.encoder.");   // a one-shot run does not need the encoder again (its network stays described but is not run)
                cu(cudaDeviceSynchronize(), "voices"); t_voices = now();
            }
            // the prompt's embeddings: the token table, with the voices' connector outputs at the masked positions
            bf16* E = b_E.need((size_t)L * H, "prompt embeddings");
            {
                std::vector<uint8_t> h((size_t)L * H * 2, 0);
                for (int i = 0; i < L; ++i) if (!prompt.speech_mask[i]) memcpy(&h[(size_t)i * H * 2], emb_row(prompt.ids[i]), (size_t)H * 2);
                cu(cudaMemcpy(E, h.data(), h.size(), cudaMemcpyHostToDevice), "prompt embeddings");
                int i = 0; size_t at = 0;
                for (int v = 0; v < nv; ++v) {
                    while (i < L && !prompt.speech_mask[i]) ++i;
                    for (int f = 0; f < frames[v]; ++f) if (i + f >= L || !prompt.speech_mask[i + f]) throw EngineError("turboc: the prompt's voice positions do not match the clips");
                    cu(cudaMemcpy(E + (size_t)i * H, vemb + at * H, (size_t)frames[v] * H * sizeof(bf16), cudaMemcpyDeviceToDevice), "voice rows"); i += frames[v]; at += frames[v];
                }
                for (; i < L; ++i) if (prompt.speech_mask[i]) throw EngineError("turboc: more voice positions in the prompt than voice frames");
            }
            if (!begun) {
                dump_dev(a.dump, "prompt_embeds.bf16", E, (size_t)L * H * 2);
                if (!a.dump.empty()) { FILE* f = fopen((a.dump + "/prompt_ids.txt").c_str(), "w"); if (f) { for (int i = 0; i < L; ++i) fprintf(f, "%d %d\n", prompt.ids[i], (int)prompt.speech_mask[i]); fclose(f); } }
            }
            slab(0, L + 2, 0); slab(1, 2, 0);
            dec.reset(); senc.reset();
            if (!begun) {
                cu(cudaDeviceSynchronize(), "setup"); t_setup = now();
                say("turboc: prompt %d tokens (%d voice frames in %d clips), up to %d steps; weights on the GPU %.2f GiB\n", L, (int)vtot, nv, max_steps, W.bytes / 1073741824.0);
            }
            // prefill: the language model over the whole prompt
            for (int o = 0; o < L; o += MAXR) {
                const int T = std::min<int>(MAXR, L - o);
                ok(vvn_lm_tokens(E + (size_t)o * H, hbuf, T, kP.data(), vP.data(), capP, o, o), "vvn_lm_tokens (prefill)");
                if (o + T >= L) cu(cudaMemcpyAsync(cond, hbuf + (size_t)(T - 1) * H, (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0), "last hidden");
            }
            cu(cudaDeviceSynchronize(), "prefill");
            if (!begun) { dump_dev(a.dump, "prefill_last.bf16", cond, (size_t)H * 2); t_prefill = now(); }
            nP = L; nN = 0; first = true; begun = true;
        };
        Steps& st = tables(a.steps);
        begin_take();

        // ---- the guards (TurboC-2): a watcher over the audio as it is decoded (vv_guard.hpp), with examples/serve.py's settings
        std::unique_ptr<vvg::Watch> watch, first_watch;   // first_watch: after a heal, the watcher that gave the take up (its report is kept)
        double join_s = 0, t_heal = 0;
        if (a.guards != "off") {
            watch.reset(new vvg::Watch()); vvg::Watch& w = *watch; w.init(); w.mode = a.guards; w.seed = a.seed; w.SAVE_EVERY = 2; w.BACK = 0.5;
            w.force_at = a.force_at; w.force_back = a.force_back; w.heal = a.heal; w.split = a.force_heal;
            if (a.ast) {
                if (!ast_.ready()) throw std::runtime_error("turboc: --ast requires --ast-dir DIR");
                w.guards.insert("ast");
                w.ast_fn = [this](const float* x, int n) { return ast_.score(x, n); };
            }
            for (auto& g : a.guards_off) w.guards.erase(g);
            std::vector<std::string> nm; std::vector<vvg::ClipFloor> cf; std::vector<vvg::ClipLead> cl;
            for (auto& v : vm) { nm.push_back(v.name); cf.push_back(v.gfloor); cl.push_back(v.glead); }
            w.set_limits(vvg::floor_limits_from(nm, cf, a.voice_floor), vvg::lead_limits_from(nm, cl, a.lead_limit));
            if (!quiet) w.log = [](const std::string& m) { fprintf(stderr, "turboc guard:%s\n", m.c_str()); fflush(stderr); };
            if (!a.keep_dir.empty()) { mkdir(a.keep_dir.c_str(), 0755); const std::string kd = a.keep_dir; w.keep = [kd](const std::string& name, const float* x, size_t n) { vv::write_wav16(kd + "/" + name, x, n, 24000); }; }
        }
        // A snapshot is the loop state at the top of a step. The positive KV cache is append-only, so its length restores it; the
        // negative one is started over at every speech_start (its slots are written again from 0), so its live part is copied
        // aside there (negsegs) and kept while a held snapshot is older than that step.
        struct SnapData { bool pre = false; int nP = 0, nN = 0, held = 0, held_n = 0, n_held = 0, n_frames = 0; size_t ntok = 0, npcm = 0; unsigned long long rs = 0, ro = 0; std::vector<uint16_t> hid; Net::State d, s; };
        struct NegSeg { long step = 0; int n = 0; std::vector<uint16_t> kv; };
        std::map<int, SnapData> snapd; std::vector<NegSeg> negsegs; int snap_next = 0; unsigned long long take_seed = a.seed;
        auto prune = [&]() {
            std::set<int> alive; long oldest = LONG_MAX; for (auto& x : watch->snaps) { alive.insert(x.id); oldest = std::min(oldest, x.step); }
            for (auto it = snapd.begin(); it != snapd.end();) { if (!alive.count(it->first)) it = snapd.erase(it); else ++it; }
            negsegs.erase(std::remove_if(negsegs.begin(), negsegs.end(), [&](const NegSeg& g) { return g.step < oldest; }), negsegs.end());
        };

        // ---- the loop
        int held = 0, held_n = 0, n_frames = 0, n_held = 0; bool finished = false, stopped = false; long redone = 0;
        std::vector<int> tokens; std::vector<float> pcm; std::vector<float> last_chunk; std::vector<uint16_t> ab(HOP);
        struct File { FILE* f = nullptr; ~File() { if (f) fclose(f); } } tf, lf, sf, sa;
        if (!a.dump.empty()) { tf.f = fopen((a.dump + "/steps.txt").c_str(), "w"); lf.f = fopen((a.dump + "/latents.bf16").c_str(), "wb"); }
        if (watch && !a.session.empty()) {   // for the decision test: what the watcher was given and what it answered, step by step
            sf.f = fopen((a.session + ".txt").c_str(), "w"); sa.f = fopen((a.session + ".f32").c_str(), "wb");
            if (!sf.f || !sa.f) throw std::runtime_error("turboc: cannot write the session log " + a.session);
            fprintf(sf.f, "%s\n", watch->session_header().c_str());
        }
        int cap2[2], n2[2], pos2[2], ks2[2] = {0, 0};
        const long raw_cap = watch ? 8L * max_steps : (long)max_steps;   // with the guards, redone steps need room; the cap is on net progress
        for (long step = 0; step < raw_cap; ++step) {
            if (watch) {
                const vvg::Cmd c = watch->tick(step);
                if (sf.f) fprintf(sf.f, "T %ld %d %ld %d %llu\n", step, c.heal ? 4 : (int)c.kind, c.kind == vvg::Cmd::RESTORE ? c.snap.step : -1L, c.keep_rng ? 1 : 0, c.kind == vvg::Cmd::RESTORE && !c.keep_rng ? watch->fresh_seed() : 0ULL);
                if (c.kind == vvg::Cmd::SAVE) {
                    SnapData d; d.pre = first; d.ntok = tokens.size(); d.npcm = pcm.size();
                    if (first) { d.rs = take_seed; d.ro = 0; }   // the start snapshot: the stream as it was before the voice noise
                    else {
                        d.rs = rng.seed; d.ro = rng.offset; d.nP = nP; d.nN = nN; d.held = held; d.held_n = held_n; d.n_held = n_held; d.n_frames = n_frames;
                        d.hid.resize((size_t)3 * H);
                        cu(cudaMemcpy(d.hid.data(), cond, (size_t)2 * H * 2, cudaMemcpyDeviceToHost), "snapshot");
                        cu(cudaMemcpy(d.hid.data() + 2 * H, Ecur, (size_t)H * 2, cudaMemcpyDeviceToHost), "snapshot");
                        dec.save(d.d); senc.save(d.s);
                    }
                    const int id = snap_next++; snapd[id] = std::move(d); watch->push(step, id); prune();
                } else if (c.kind == vvg::Cmd::RESTORE) {
                    const SnapData& d = snapd.at(c.snap.id); const bool pre = d.pre;
                    if (c.keep_rng) { if (a.test_break != "rng") { rng.seed = d.rs; rng.offset = d.ro; } }
                    else { rng.seed = (c.heal && pre) ? a.seed + 101ULL : watch->fresh_seed(); rng.offset = 0; }   // a heal from the start: the heal's own stream
                    tokens.resize(d.ntok); pcm.resize(d.npcm);
                    if (d.pre) {   // from the start: fresh voice noise, the prompt read again
                        take_seed = rng.seed; negsegs.clear(); held = held_n = n_held = n_frames = 0; last_chunk.clear();
                        begin_take();
                    } else {
                        const NegSeg* g = nullptr; for (auto& x : negsegs) if (x.step >= c.snap.step) { g = &x; break; }
                        if (g && a.test_break != "negseg") {   // a speech_start since the snapshot wrote over the negative cache from slot 0: put its slots back
                            size_t o = 0;
                            for (int i = 0; i < NL; ++i) for (void* b : {kN[i], vN[i]}) for (int h = 0; h < NKV; ++h) {
                                cu(cudaMemcpy((bf16*)b + (size_t)h * capN * D, &g->kv[o], (size_t)g->n * D * sizeof(bf16), cudaMemcpyHostToDevice), "negative cache restore"); o += (size_t)g->n * D;
                            }
                        }
                        const long from = c.snap.step;
                        negsegs.erase(std::remove_if(negsegs.begin(), negsegs.end(), [&](const NegSeg& x) { return x.step >= from; }), negsegs.end());
                        nP = d.nP; nN = d.nN; held = d.held; held_n = d.held_n; n_held = d.n_held; n_frames = d.n_frames;
                        cu(cudaMemcpy(cond, d.hid.data(), (size_t)2 * H * 2, cudaMemcpyHostToDevice), "snapshot restore");
                        cu(cudaMemcpy(Ecur, d.hid.data() + 2 * H, (size_t)H * 2, cudaMemcpyHostToDevice), "snapshot restore");
                        if (a.test_break != "conv") { dec.load(d.d); senc.load(d.s); }
                        if (pcm.size() >= (size_t)HOP) last_chunk.assign(pcm.end() - HOP, pcm.end()); else last_chunk.clear();
                    }
                    redone = watch->redone; prune();
                    if (c.heal) {
                        // Heal, in place: the state is the heal point's and the stream is fresh (the first watcher's own draw; or seed + 101
                        // for a take started over). From here the take goes on under a new watcher that adopts the kept audio, and the
                        // steps are numbered as the reference's heal call numbers them: 1 for the step that runs now (0 for a fresh take).
                        // Every snapshot belongs to the first watcher and is dropped. The tail-hold counters stay (D-H6).
                        if (first_watch) throw EngineError("turboc: a heal's watcher asked for a heal");
                        first_watch = std::move(watch); watch.reset(new vvg::Watch()); vvg::heal_adopt(*watch, *first_watch, c.snap); watch->init();
                        join_s = c.snap.nbuf / 24000.0; t_heal = now(); snapd.clear(); negsegs.clear(); redone = watch->redone;
                        if (sf.f) fprintf(sf.f, "J %ld %ld %llu\n%s\n", c.snap.nbuf, c.snap.step - c.snap.redone, c.keep_rng ? 0ULL : rng.seed, watch->session_header().c_str());   // rng.seed: the stream this engine set
                        if (pre) { step = -1; continue; }   // a fresh take: its own step 0 (and start snapshot) next
                        step = 1;
                    }
                } else if (c.kind == vvg::Cmd::STOP) { stopped = true; break; }
                if (step - redone >= max_steps) break;
            }
            if (!first) {   // positive and (speculative) negative rows take the same input
                if (nP + 1 > capP) slab(0, nP + 1, nP);
                if (nN + 1 > capN) slab(1, nN + 1, nN);
                cap2[0] = capP; cap2[1] = capN; n2[0] = nP; n2[1] = nN; pos2[0] = nP; pos2[1] = nN;
                ok(vvn_lm_step(Ecur, Ecur, cond, 1, kptr.data(), vptr.data(), cap2, n2, pos2, ks2), "vvn_lm_step");
                nP += 1;
            }
            ok(vvn_linear_bf16(cond, Wv, nullptr, lg, 1, NV, H), "token head");
            float u = 0.f; uint16_t lb[16]; float lf32[16];
            if (!a.greedy) { rng.draw(ud, 1, 1); cu(cudaMemcpy(&u, ud, 4, cudaMemcpyDeviceToHost), "uniform"); }
            cu(cudaMemcpy(lb, lg, (size_t)NV * 2, cudaMemcpyDeviceToHost), "logits");
            for (int i = 0; i < NV; ++i) lf32[i] = bf16_to_f32(lb[i]);
            const int pick = vv::sample_token(lf32, NV, !a.greedy, a.temperature, a.top_p, u);
            if (pick < 0) throw EngineError("turboc: the token probabilities at step " + std::to_string(step) + " are not a distribution");
            int tok = valid[pick]; bool was_held = false;
            if (forced) {   // record this step's own choice, continue with the other renderer's
                if (tf.f) { fprintf(tf.f, "%ld %d %.9g %d", step, tok, u, 0); for (int i = 0; i < NV; ++i) fprintf(tf.f, " %.9g", lf32[i]); fprintf(tf.f, "\n"); }
                tok = f_tok[step];
                if (std::find(valid.begin(), valid.end(), tok) == valid.end()) throw std::runtime_error("turboc: a forced token is not a valid token");
            } else if (a.tail_hold || watch) {
                // vv_fast: a speech_end while the last 20 ms are still loud becomes one more frame. With the guards, a take that
                // would end on a cliff is held one step too, so the next check can roll it back (vv_rollback's end-cliff guard);
                // only a tail-loud hold counts against the tail budget.
                if (tok != tk.speech_end) held = 0;
                else {
                    const bool tl = a.tail_hold && held < 6 && held_n < 18 && !last_chunk.empty() && vv::tail_loud(last_chunk.data(), (int)last_chunk.size());
                    bool ec = false;
                    if (!tl && watch && !pcm.empty()) { ec = watch->end_cliff(); if (sf.f) fprintf(sf.f, "E %ld %d\n", step, ec ? 1 : 0); }
                    if (tl || ec) { tok = tk.speech_diffusion; if (tl) { ++held; ++held_n; ++n_held; was_held = true; } }
                }
            }
            tokens.push_back(tok);
            if (tf.f && !forced) { fprintf(tf.f, "%ld %d %.9g %d", step, tok, u, was_held ? 1 : 0); for (int i = 0; i < NV; ++i) fprintf(tf.f, " %.9g", lf32[i]); fprintf(tf.f, "\n"); }
            if (tok == tk.eos) { finished = true; break; }
            if (tok == tk.speech_end) { dec.zero(); senc.zero(); }
            if (tok == tk.speech_start) {   // the negative side starts over: nothing before is visible again
                if (watch && nN > 0) {
                    NegSeg g; g.step = step; g.n = nN; g.kv.resize((size_t)NL * 2 * NKV * nN * D); size_t o = 0;
                    for (int i = 0; i < NL; ++i) for (void* b : {kN[i], vN[i]}) for (int h = 0; h < NKV; ++h) {
                        cu(cudaMemcpy(&g.kv[o], (bf16*)b + (size_t)h * capN * D, (size_t)nN * D * sizeof(bf16), cudaMemcpyDeviceToHost), "negative cache save"); o += (size_t)nN * D;
                    }
                    negsegs.push_back(std::move(g));
                }
                nN = 0;
            }
            if (tok == tk.speech_diffusion) {
                if (first) {   // the negative side's first token (speech_start, alone): there was no merged step to carry it
                    ok(vvn_lm_tokens(Wv + (size_t)i_start * H, cond + H, 1, kN.data(), vN.data(), capN, 0, 0), "vvn_lm_tokens (negative)");
                }
                nN += 1;
                rng.draw(noise, VAE, 0); k_to_bf16<<<GRID(VAE)>>>(noise, noise_b, VAE);
                ok(vvn_diff_run(cond, noise_b, lat, 1, a.steps, st.temb.data(), st.sol.coef.data(), a.cfg), "vvn_diff_run");
                if (lf.f) { uint16_t q[512]; cu(cudaMemcpy(q, lat, (size_t)VAE * 2, cudaMemcpyDeviceToHost), "latent"); fwrite(q, 2, VAE, lf.f); }
                if (forced) {
                    if ((size_t)(n_frames + 1) * VAE > f_lat.size()) throw std::runtime_error("turboc: the forced latents ran out");
                    cu(cudaMemcpy(lat, &f_lat[(size_t)n_frames * VAE], (size_t)VAE * 2, cudaMemcpyHostToDevice), "forced latent");
                }
                k_unscale<<<GRID(VAE)>>>(lat, scale, bias, lat_s, VAE);
                dec.run(lat_s, 1, false, audio);
                senc.run(audio, HOP, false, sem);
                connect(CA, lat, ea, 1); connect(CS, sem, es, 1);
                k_add<<<GRID(H)>>>(ea, es, Ecur, H);
                cu(cudaMemcpy(ab.data(), audio, (size_t)HOP * 2, cudaMemcpyDeviceToHost), "audio");
                last_chunk.resize(HOP); for (int i = 0; i < HOP; ++i) last_chunk[i] = bf16_to_f32(ab[i]);
                pcm.insert(pcm.end(), last_chunk.begin(), last_chunk.end()); ++n_frames;
                if (watch) { watch->append(last_chunk.data(), HOP); if (sa.f) fwrite(last_chunk.data(), 4, HOP, sa.f); if (sf.f) fprintf(sf.f, "A %ld %d\n", step, HOP); }
            } else {
                const int ti = (int)(std::find(valid.begin(), valid.end(), tok) - valid.begin());
                cu(cudaMemcpyAsync(Ecur, Wv + (size_t)ti * H, (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0), "token embedding");
            }
            first = false;
        }
        cu(cudaDeviceSynchronize(), "loop");
        const double t_loop = now();
        res.steps = (int)tokens.size(); res.frames = n_frames; res.tail_held = n_held; res.finished = finished || forced || stopped;
        res.voices_s = t_voices - t_start; res.prefill_s = t_prefill - t_setup; res.loop_s = t_loop - t_prefill;
        int issues_left = 0;
        if (watch) {
            res.guard = first_watch ? vvg::merged_report(*first_watch, *watch, join_s, t_loop - t_heal) : watch->report_json();
            res.rollbacks = watch->rollbacks + (first_watch ? first_watch->rollbacks : 0); res.healed = (bool)first_watch; res.join_s = join_s;
            issues_left = (int)watch->issues.size(); if (first_watch) for (auto& i : first_watch->issues) if (i.t0 < join_s) ++issues_left;
            if (sf.f) fprintf(sf.f, "R %s\n", res.guard.c_str());
        }
        if (pcm.empty()) throw NoAudio("no audio: the model produced no speech for this job; nothing was written");
        vv::write_wav16(a.out, pcm.data(), pcm.size(), 24000);
        if (!a.dump.empty()) { FILE* f = fopen((a.dump + "/audio.f32").c_str(), "wb"); if (f) { fwrite(pcm.data(), 4, pcm.size(), f); fclose(f); } }
        res.audio_s = pcm.size() / 24000.0; res.total_s = now() - t_start; ++renders;
        say("turboc: %d steps, %d frames, %.2f s of audio%s%s\n", res.steps, n_frames, res.audio_s, res.finished ? "" : " (STEP CAP reached: the take may be cut short)", n_held ? " (tail hold used)" : "");
        if (watch) say("turboc: guards %s: %d rollbacks, %d issues left%s%s\n", a.guards.c_str(), res.rollbacks, issues_left, stopped ? " (STOPPED by the speech guard)" : "",
                       first_watch ? vvg::fs(" (HEALED from %.2f s)", join_s).c_str() : "");
        say("turboc: voices %.2f s (%d encoded), setup %.2f s, prefill %.2f s, loop %.2f s (%.1f ms per step, %.3f s per second of audio); render %.2f s\n",
            res.voices_s, res.voice_misses, t_setup - t_voices, res.prefill_s, res.loop_s, 1000.0 * res.loop_s / std::max(res.steps, 1), res.loop_s / res.audio_s, res.total_s);
        return res;
    }
};


// ---- resident mode: the engine stays loaded and a small HTTP/1.1 server takes one request at a time (the listen queue is
// the queue). POST /render {"text" | "script", "speakers": [wav per speaker], "out", "seed", "cfg", "temperature", "top_p",
// "do_sample", "steps"} -> {"out", "audio_s", "render_s", "seed", "capped", "tail", ...} or {"error", "out": null}; GET /health.
// The field names are examples/serve.py's, for the part of it TurboC-1 has: no /batch, no guards, and the text must already
// be "Speaker N: ..." lines (serve.py's script clean-up is not applied). Files are confined as there: voices inside
// --voices-dir, the output inside --out-dir, a script file inside --in-dir.
struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };   // HTTP 403

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\"; else if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += (char)c;
    }
    return o + "\"";
}
std::string real_dir(const std::string& d) { char r[4096]; struct stat sb; if (!realpath(d.c_str(), r) || stat(r, &sb) != 0 || !S_ISDIR(sb.st_mode)) throw std::runtime_error("turboc serve: not a directory: " + d); return r; }
bool inside(const std::string& x, const std::string& root) { return x == root || (x.size() > root.size() && x.compare(0, root.size(), root) == 0 && x[root.size()] == '/'); }
// A file the request names, confined to root (a resolved directory): a relative path is taken inside it, and after symlinks are
// resolved the file must lie inside it. existing false: the file may be new; its directory is created (inside root only).
std::string confined(const std::string& path, const std::string& root, const char* what, bool existing) {
    if (path.empty() || path.find('\0') != std::string::npos || path.size() > 2000) throw Refused(std::string("bad path for ") + what);
    std::string p = path[0] == '/' ? path : root + "/" + path; char r[4096];
    if (existing) {
        if (!realpath(p.c_str(), r)) throw std::runtime_error(std::string("no such file for ") + what);
        if (!inside(r, root)) throw Refused(std::string(what) + " is outside the directory this server reads it from");
        return r;
    }
    std::vector<std::string> parts; { std::stringstream ss(p); std::string c; while (std::getline(ss, c, '/')) { if (c.empty() || c == ".") continue; if (c == "..") throw Refused(std::string(what) + " may not contain '..'"); parts.push_back(c); } }
    if (parts.empty()) throw Refused(std::string("bad path for ") + what);
    const std::string base = parts.back(); parts.pop_back();
    std::string dir = "/"; 
    for (auto& c : parts) {
        const std::string next = (dir == "/" ? "" : dir) + "/" + c;
        if (realpath(next.c_str(), r)) { dir = r; continue; }
        if (!inside(dir, root)) throw Refused(std::string(what) + " is outside the directory this server writes to");
        if (mkdir(next.c_str(), 0755) != 0 || !realpath(next.c_str(), r)) throw std::runtime_error(std::string("cannot create the directory for ") + what);
        dir = r;
    }
    if (!inside(dir, root)) throw Refused(std::string(what) + " is outside the directory this server writes to");
    const std::string full = dir + "/" + base;
    if (realpath(full.c_str(), r) && !inside(r, root)) throw Refused(std::string(what) + " is outside the directory this server writes to");
    return full;
}

struct Request { std::string method, path, body; std::map<std::string, std::string> h; };
void send_all(int fd, const std::string& s) { size_t o = 0; while (o < s.size()) { ssize_t k = send(fd, s.data() + o, s.size() - o, MSG_NOSIGNAL); if (k <= 0) return; o += (size_t)k; } }
void reply(int fd, int code, const std::string& body) {
    const char* m = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" : code == 408 ? "Request Timeout" : code == 413 ? "Payload Too Large" : code == 415 ? "Unsupported Media Type" : "Internal Server Error";
    send_all(fd, "HTTP/1.1 " + std::to_string(code) + " " + m + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
}
// 0, or the HTTP status to answer with.
int read_request(int fd, Request& q) {
    const size_t MAX_HEAD = 16384, MAX_BODY = 1 << 20; std::string buf; char tmp[8192]; size_t he;
    while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > MAX_HEAD) return 400;
        const ssize_t k = recv(fd, tmp, sizeof tmp, 0); if (k <= 0) return 408; buf.append(tmp, (size_t)k);
    }
    std::stringstream hs(buf.substr(0, he)); std::string line;
    if (!std::getline(hs, line)) return 400;
    { std::stringstream ls(line); std::string ver; if (!(ls >> q.method >> q.path >> ver)) return 400; const size_t qm = q.path.find('?'); if (qm != std::string::npos) q.path.resize(qm); }
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t c = line.find(':'); if (c == std::string::npos) continue;
        std::string k = line.substr(0, c), v = line.substr(c + 1); for (auto& ch : k) ch = (char)tolower((unsigned char)ch);
        const size_t a = v.find_first_not_of(" \t"), b = v.find_last_not_of(" \t"); q.h[k] = a == std::string::npos ? "" : v.substr(a, b - a + 1);
    }
    if (q.h.count("transfer-encoding")) return 400;
    size_t len = 0;
    if (q.h.count("content-length")) { const std::string& v = q.h["content-length"]; if (v.empty() || v.size() > 9 || v.find_first_not_of("0123456789") != std::string::npos) return 400; len = std::stoul(v); }
    if (len > MAX_BODY) return 413;
    if (q.h.count("expect") && q.h["expect"].find("100-continue") != std::string::npos) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    q.body = buf.substr(he + 4);
    while (q.body.size() < len) { const ssize_t k = recv(fd, tmp, sizeof tmp, 0); if (k <= 0) return 408; q.body.append(tmp, (size_t)k); }
    q.body.resize(len);
    return 0;
}

int serve(Engine& eng, const Args& a) {
    const std::string vroot = real_dir(a.voices_dir), oroot = real_dir(a.out_dir), iroot = a.in_dir.empty() ? "" : real_dir(a.in_dir);
    const std::string host = a.host == "localhost" ? "127.0.0.1" : a.host; const bool loop = host.compare(0, 4, "127.") == 0;
    signal(SIGPIPE, SIG_IGN);
    const int ls = socket(AF_INET, SOCK_STREAM, 0); if (ls < 0) throw std::runtime_error("turboc serve: cannot open a socket");
    int one = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons((uint16_t)a.port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) throw std::runtime_error("turboc serve: --host must be an IPv4 address");
    if (bind(ls, (sockaddr*)&addr, sizeof addr) != 0 || listen(ls, 64) != 0) throw std::runtime_error("turboc serve: cannot listen on " + host + ":" + std::to_string(a.port) + " (" + strerror(errno) + ")");
    fprintf(stderr, "turboc: model loaded in %.2f s (weights on the GPU %.2f GiB); serving on http://%s:%d\n", eng.load_s, eng.W.bytes / 1073741824.0, host.c_str(), a.port); fflush(stderr);
    for (;;) {
        const int fd = accept(ls, nullptr, nullptr); if (fd < 0) continue;
        timeval tv{30, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        Request q; const int bad = read_request(fd, q);
        if (bad) { reply(fd, bad, "{\"error\": \"bad request\"}"); close(fd); continue; }
        try {
            if (loop) {   // bound to a loopback address: refuse a request that reached it under another host name
                std::string hn = q.h.count("host") ? q.h["host"] : ""; if (hn.rfind(']') != std::string::npos) hn.resize(hn.rfind(']') + 1); else if (hn.find(':') != std::string::npos) hn.resize(hn.find(':'));
                if (!(hn == "localhost" || hn == "[::1]" || hn.compare(0, 4, "127.") == 0)) throw Refused("this server answers only under a loopback host name");
            }
            if (q.method == "GET" && q.path == "/health") {
                reply(fd, 200, std::string("{\"status\": \"ok\", \"engine\": \"turboc-2\", \"renders\": ") + std::to_string(eng.renders) + ", \"voices_in_memory\": " + std::to_string(eng.voices_.size()) + ", \"guards\": " + (a.job.guards != "off" ? "true" : "false") + ", \"ast\": " + (eng.ast_.ready() ? "true" : "false") + "}");
            } else if (q.method == "POST" && q.path == "/render") {
                if (q.h["content-type"].compare(0, 16, "application/json") != 0) { reply(fd, 415, "{\"error\": \"Content-Type must be application/json\"}"); close(fd); continue; }
                vvt::JsonParser jp(q.body); const vvt::Json j = jp.document();
                if (j.kind != vvt::Json::Obj) throw std::runtime_error("the body must be a JSON object");
                auto num = [&](const char* k, double lo, double hi, double def) { const vvt::Json* v = j.get(k); if (!v || v->kind == vvt::Json::Null) return def; if (v->kind != vvt::Json::Num || !(v->num >= lo) || !(v->num <= hi)) throw std::runtime_error(std::string("\"") + k + "\" is not a number in range"); return v->num; };
                auto truthy = [&](const char* k) { const vvt::Json* v = j.get(k); return v && ((v->kind == vvt::Json::Bool && v->b) || v->kind == vvt::Json::Arr || v->kind == vvt::Json::Obj || v->kind == vvt::Json::Str); };
                if (truthy("names")) throw std::runtime_error("\"names\" is not supported: write the script as 'Speaker N: text' lines");
                Job job; job.guards = a.job.guards; job.guards_off = a.job.guards_off; job.voice_floor = a.job.voice_floor; job.lead_limit = a.job.lead_limit; job.heal = a.job.heal; job.ast = a.job.ast || eng.ast_.ready();
                {   // the guards, with examples/serve.py's field names
                    const vvt::Json *ac = j.get("autocorrect"), *go = j.get("guards_off"), *vf = j.get("voice_floor"), *ll = j.get("lead_limit"), *vl = j.get("voice_lead"), *ja = j.get("ast");
                    if (ac && ac->kind == vvt::Json::Bool) job.guards = ac->b ? "live" : "off"; else if (ac && ac->kind != vvt::Json::Null) throw std::runtime_error("\"autocorrect\" must be true or false");
                    if (ja && ja->kind == vvt::Json::Bool) job.ast = ja->b; else if (ja && ja->kind != vvt::Json::Null) throw std::runtime_error("\"ast\" must be true or false");
                    if (job.ast && job.guards != "off" && !eng.ast_.ready()) throw std::runtime_error("AST model not loaded: start turboc serve with --ast-dir DIR, or send \"ast\": false");
                    job.ast = job.ast && job.guards != "off";
                    if (go && go->kind != vvt::Json::Null) {
                        if (go->kind != vvt::Json::Arr) throw std::runtime_error("\"guards_off\" must be a list of strings");
                        job.guards_off.clear(); for (auto& g : go->arr) { if (g.kind != vvt::Json::Str) throw std::runtime_error("\"guards_off\" must be a list of strings"); job.guards_off.push_back(g.str); }
                    }
                    if (vf && vf->kind == vvt::Json::Bool) job.voice_floor = vf->b; else if (vf && vf->kind != vvt::Json::Null) throw std::runtime_error("\"voice_floor\" must be true or false");
                    if (vl && vl->kind == vvt::Json::Bool) job.lead_limit = vl->b ? "8" : "strict";
                    if (ll && ll->kind == vvt::Json::Str) job.lead_limit = ll->str; else if (ll && ll->kind == vvt::Json::Num) { char nb[64]; snprintf(nb, sizeof nb, "%.17g", ll->num); job.lead_limit = nb; }
                    else if (ll && ll->kind != vvt::Json::Null) throw std::runtime_error("\"lead_limit\" must be \"strict\", \"off\" or a margin in dB");
                    const vvt::Json* hl = j.get("heal");   // serve.py: heal = autocorrect and the job's "heal" (else the server's setting)
                    if (hl && hl->kind == vvt::Json::Bool) job.heal = hl->b; else if (hl && hl->kind != vvt::Json::Null) throw std::runtime_error("\"heal\" must be true or false");
                    job.heal = job.heal && job.guards == "live";
                }
                const vvt::Json *t = j.get("text"), *sc = j.get("script"), *sp = j.get("speakers"), *out = j.get("out"), *ds = j.get("do_sample");
                if ((t != nullptr) == (sc != nullptr)) throw std::runtime_error("send exactly one of \"text\" and \"script\"");
                if (t) { if (t->kind != vvt::Json::Str) throw std::runtime_error("\"text\" must be a string"); job.script = t->str; }
                else { if (sc->kind != vvt::Json::Str) throw std::runtime_error("\"script\" must be a path"); if (iroot.empty()) throw std::runtime_error("this server was started without --in-dir: send \"text\""); job.script = vvt::slurp(confined(sc->str, iroot, "script", true)); }
                if (job.script.size() > 200000) throw std::runtime_error("the script is too long");
                if (!sp || sp->kind != vvt::Json::Arr || sp->arr.size() > 16) throw std::runtime_error("\"speakers\" must be a list of voice clips");
                for (auto& v : sp->arr) { if (v.kind != vvt::Json::Str) throw std::runtime_error("\"speakers\" must be a list of voice clips"); job.voices.push_back(confined(v.str, vroot, "a voice clip", true)); }
                if (!out || out->kind != vvt::Json::Str) throw std::runtime_error("\"out\" must be a path");
                job.out = confined(out->str, oroot, "out", false);
                const vvt::Json* sd = j.get("seed");
                if (sd && sd->kind != vvt::Json::Null) job.seed = (unsigned long long)num("seed", 0, 9007199254740992.0, 0);
                else { unsigned char b[3] = {1, 2, 3}; FILE* f = fopen("/dev/urandom", "rb"); if (f) { if (fread(b, 1, 3, f) != 3) b[0] = (unsigned char)time(nullptr); fclose(f); } job.seed = (((unsigned)b[0] << 16) | ((unsigned)b[1] << 8) | b[2]) % 900000 + 100000; }
                job.cfg = (float)num("cfg", 1e-6, 20, job.cfg); job.temperature = (float)num("temperature", 1e-6, 5, job.temperature); job.top_p = num("top_p", 1e-6, 1, job.top_p);
                job.steps = (int)num("steps", 1, 100, a.job.steps);
                if (ds && ds->kind == vvt::Json::Bool && !ds->b) job.greedy = true;
                std::string body;
                try {
                    const Result r = eng.render(job); char nb[512];
                    snprintf(nb, sizeof nb, ", \"audio_s\": %.1f, \"render_s\": %.2f, \"seed\": %llu, \"capped\": %s, \"tail\": %d, \"steps\": %d, \"frames\": %d, \"prompt_tokens\": %d, \"voices_encoded\": %d, \"rollbacks\": %d, \"healed\": %s, \"engine\": \"turboc\", \"guard\": ",
                             r.audio_s, r.total_s, job.seed, r.finished ? "false" : "true", r.tail_held, r.steps, r.frames, r.prompt_tokens, r.voice_misses, r.rollbacks, r.healed ? "true" : "false");
                    body = "{\"out\": " + jstr(out->str) + nb + (r.guard.empty() ? std::string("null") : r.guard) + "}";
                } catch (const NoAudio& e) {   // as serve.py: no file for this job, and an older file at that path must not be read as this take
                    remove(job.out.c_str());
                    body = "{\"error\": " + jstr(e.what()) + ", \"out\": null, \"audio_s\": 0.0, \"seed\": " + std::to_string(job.seed) + ", \"engine\": \"turboc-2\"}";
                } catch (...) {
                    remove(job.out.c_str());
                    throw;
                }
                reply(fd, 200, body);
            } else reply(fd, 404, "{\"error\": \"GET /health or POST /render\"}");
        } catch (const Refused& e) { reply(fd, 403, "{\"error\": " + jstr(e.what()) + "}");
        } catch (const EngineError& e) { fprintf(stderr, "turboc: INTERNAL ERROR: %s\n", e.what()); fflush(stderr); reply(fd, 500, "{\"error\": \"internal error (see the server's log)\"}");
        } catch (const std::exception& e) { reply(fd, 400, "{\"error\": " + jstr(e.what()) + "}"); }
        close(fd);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) { usage(); return 2; }
        const double t0 = now(); Args a = parse(argc, argv);
        if (!a.serve) {
            if (!a.ast_dir.empty() && a.job.guards != "off") a.job.ast = true;
            check_job(a.job); a.job.script = a.script_file.empty() ? a.text : vvt::slurp(a.script_file);
        }
        Engine eng; eng.quiet = a.quiet && !a.serve; eng.resident = a.serve;
        eng.load(a.model, a.tokenizer);
        if (!a.ast_dir.empty()) eng.load_ast(a.ast_dir);
        if (a.serve) return serve(eng, a);
        Result r;
        try { r = eng.render(a.job); } catch (...) { if (!a.job.out.empty()) remove(a.job.out.c_str()); throw; }
        if (!a.quiet) fprintf(stderr, "turboc: model load %.2f s; whole run %.2f s\n", eng.load_s, now() - t0);
        printf("{\"out\": \"%s\", \"steps\": %d, \"frames\": %d, \"audio_s\": %.3f, \"finished\": %s, \"tail_held\": %d, \"prompt_tokens\": %d, \"loop_s\": %.3f, \"ms_per_step\": %.2f, \"prefill_s\": %.3f, \"voices_s\": %.3f, \"load_s\": %.3f, \"total_s\": %.3f, \"rollbacks\": %d, \"healed\": %s, \"guard\": %s}\n",
               a.job.out.c_str(), r.steps, r.frames, r.audio_s, r.finished ? "true" : "false", r.tail_held, r.prompt_tokens, r.loop_s, 1000.0 * r.loop_s / std::max(r.steps, 1), r.prefill_s, r.voices_s, eng.load_s, now() - t0,
               r.rollbacks, r.healed ? "true" : "false", r.guard.empty() ? "null" : r.guard.c_str());
        return r.finished ? 0 : 3;
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
