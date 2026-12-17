// SPDX-License-Identifier: MIT
// turboc.cu: VibeVoice-TurboC-1, a standalone renderer. A script and one voice clip per speaker in, a wav out, on one GPU,
// with no Python and no PyTorch: the checkpoint is read straight from its .safetensors files.
//
//   turboc --model DIR --tokenizer DIR (--script FILE | --text "Speaker 1: ...") --voice A.wav [--voice B.wav ...] --out OUT.wav
//          [--seed 1234] [--cfg 1.3] [--steps 7] [--temperature 0.8] [--top-p 0.95] [--greedy] [--max-times 4]
//          [--no-tail-hold] [--dump DIR] [--quiet] [--force-tokens FILE --force-latents FILE]
//
// What it computes is upstream VibeVoice's generate() for one script (batch 1) with VibeVoice-turbo's changes that are not
// guards: the merged positive/negative language-model step, the diffusion solver folded into coefficients, per-job random
// streams (one seed, one take), the token head on the valid tokens only, each voice encoded alone at its own length, and the
// tail hold. No rollback guard and no heal: that is TurboC-2.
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
#include <chrono>
#include <map>
#include <sys/stat.h>

namespace {

void ok(int rc, const char* what) { if (rc) throw std::runtime_error(std::string("turboc: ") + what + " failed (" + std::to_string(rc) + ")"); }
void cu(cudaError_t e, const char* what) { if (e != cudaSuccess) throw std::runtime_error(std::string("turboc: ") + what + ": " + cudaGetErrorString(e)); }
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline uint16_t f32_to_bf16(float f) {   // round to nearest even, as torch's .to(bfloat16)
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

template <class T> T* dalloc(size_t n, const char* what) { T* p = nullptr; cu(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), what); return p; }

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
    std::vector<bf16*> buf[2]; int cur = 0; bool started = false;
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
        for (int h = 0; h < 2; ++h) { buf[h].resize(n); for (size_t i = 0; i < n; ++i) buf[h][i] = dalloc<bf16>((size_t)C[i] * ctx[i], "conv state"); }
    }
    void reset() { started = false; std::fill(len.begin(), len.end(), 0); }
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

struct Args {
    std::string model, tokenizer, script, text, out, dump, force_tokens, force_latents; std::vector<std::string> voices;
    unsigned long long seed = 1234; float cfg = 1.3f, temperature = 0.8f, top_p = 0.95f, max_times = 4.0f; int steps = 7;
    bool greedy = false, tail_hold = true, quiet = false;
};

void usage() {
    fprintf(stderr, "usage: turboc --model DIR --tokenizer DIR (--script FILE | --text TEXT) --voice A.wav [--voice B.wav ...] --out OUT.wav\n"
                    "              [--seed N] [--cfg 1.3] [--steps 7] [--temperature 0.8] [--top-p 0.95] [--greedy] [--max-times 4]\n"
                    "              [--no-tail-hold] [--dump DIR] [--quiet]\n");
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("turboc: " + k + " needs a value"); return argv[++i]; };
        if (k == "--model") a.model = val(); else if (k == "--tokenizer") a.tokenizer = val(); else if (k == "--script") a.script = val();
        else if (k == "--text") a.text = val(); else if (k == "--voice") a.voices.push_back(val()); else if (k == "--out") a.out = val();
        else if (k == "--seed") a.seed = std::stoull(val()); else if (k == "--cfg") a.cfg = std::stof(val()); else if (k == "--steps") a.steps = std::stoi(val());
        else if (k == "--temperature") a.temperature = std::stof(val()); else if (k == "--top-p") a.top_p = std::stof(val()); else if (k == "--max-times") a.max_times = std::stof(val());
        else if (k == "--greedy") a.greedy = true; else if (k == "--no-tail-hold") a.tail_hold = false; else if (k == "--dump") a.dump = val(); else if (k == "--quiet") a.quiet = true;
        else if (k == "--force-tokens") a.force_tokens = val(); else if (k == "--force-latents") a.force_latents = val();
        else throw std::runtime_error("turboc: unknown argument " + k);
    }
    if (a.model.empty() || a.tokenizer.empty() || a.out.empty() || (a.script.empty() == a.text.empty())) throw std::runtime_error("turboc: --model, --tokenizer, --out and one of --script / --text are required");
    if (a.force_tokens.empty() != a.force_latents.empty()) throw std::runtime_error("turboc: --force-tokens and --force-latents go together");
    if (a.steps < 1 || a.steps > 100 || !(a.temperature > 0.f) || !(a.top_p > 0.f) || a.top_p > 1.f || !(a.max_times > 0.f)) throw std::runtime_error("turboc: a setting is out of range");
    return a;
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

int run(const Args& a) {
    const double t_start = now();
    auto say = [&](const char* fmt, auto... x) { if (!a.quiet) { fprintf(stderr, fmt, x...); fflush(stderr); } };
    if (!a.dump.empty()) mkdir(a.dump.c_str(), 0755);

    // ---- text first: it needs no GPU, and a refused script should fail before the model loads
    vvt::Tokenizer tk; tk.load(a.tokenizer);
    const std::string script = a.script.empty() ? a.text : vvt::slurp(a.script);
    {
        vvt::Prompt probe = vvt::build_prompt(tk, script, std::vector<int>(a.voices.size(), 1));
        if ((int)a.voices.size() < probe.n_speakers) throw std::runtime_error("turboc: the script has " + std::to_string(probe.n_speakers) + " speakers but " + std::to_string(a.voices.size()) + " --voice clips were given");
    }
    std::vector<std::vector<float>> clips;
    for (auto& v : a.voices) {
        vv::Wav w = vv::read_wav(v);
        if (w.rate != 24000) throw std::runtime_error("turboc: " + v + " is " + std::to_string(w.rate) + " Hz; voice clips must be 24000 Hz (for example: ffmpeg -i in.wav -ar 24000 out.wav)");
        if (w.x.empty()) throw std::runtime_error("turboc: " + v + " holds no samples");
        vv::db_normalize(w.x); clips.push_back(std::move(w.x));
    }
    const int HOP = 3200;
    std::vector<int> frames; int fmax = 0;
    for (auto& c : clips) { frames.push_back((int)((c.size() + HOP - 1) / HOP)); fmax = std::max(fmax, frames.back()); }
    vvt::Prompt prompt = vvt::build_prompt(tk, script, frames);
    const int nv = std::min<int>((int)frames.size(), prompt.n_speakers), L = (int)prompt.ids.size();

    // ---- the model
    const std::string cfg_text = vvt::slurp(a.model + "/config.json"); vvt::JsonParser jp(cfg_text); const vvt::Json cfg = jp.value();
    const vvt::Json *dc = cfg.get("decoder_config"), *ac = cfg.get("acoustic_tokenizer_config"), *sc = cfg.get("semantic_tokenizer_config"), *hc = cfg.get("diffusion_head_config");
    const int H = (int)jnum(dc, "hidden_size", "decoder_config"), NL = (int)jnum(dc, "num_hidden_layers", "decoder_config"), NH = (int)jnum(dc, "num_attention_heads", "decoder_config"),
              NKV = (int)jnum(dc, "num_key_value_heads", "decoder_config"), NI = (int)jnum(dc, "intermediate_size", "decoder_config"), D = H / NH;
    const float lm_eps = (float)jnum(dc, "rms_norm_eps", "decoder_config"), theta = (float)jnum(dc, "rope_theta", "decoder_config");
    const int VAE = (int)jnum(ac, "vae_dim", "acoustic_tokenizer_config"), SEM = (int)jnum(sc, "vae_dim", "semantic_tokenizer_config");
    const float tok_eps = (float)jnum(ac, "layernorm_eps", "acoustic_tokenizer_config"), fix_std = (float)jnum(ac, "fix_std", "acoustic_tokenizer_config");
    const int head_layers = (int)jnum(hc, "head_layers", "diffusion_head_config"), train_steps = (int)jnum(hc, "ddpm_num_steps", "diffusion_head_config");
    const float head_eps = (float)jnum(hc, "rms_norm_eps", "diffusion_head_config");

    ok(vvn_init(), "vvn_init (cuBLAS)");
    Weights W; W.ck.open(a.model);
    const std::string M = "model.", LMp = "model.language_model.";
    const float scale = W.scalar(M + "speech_scaling_factor"), bias = W.scalar(M + "speech_bias_factor");
    const double t_open = now();

    // language model
    const int MAXR = 64, TAB = 16384;
    int max_steps = (int)std::min<double>((double)a.max_times * L, 65536.0 - L);
    if (L + 2 >= TAB) throw std::runtime_error("turboc: the prompt is " + std::to_string(L) + " tokens; this build handles up to " + std::to_string(TAB - 2));
    max_steps = std::min(max_steps, TAB - L - 1);
    ok(vvn_lm_create(NL, H, NH, NKV, NI, lm_eps, MAXR), "vvn_lm_create");
    for (int i = 0; i < NL; ++i) {
        const std::string p = LMp + "layers." + std::to_string(i) + ".";
        ok(vvn_lm_set_layer(i, W.get(p + "input_layernorm.weight"), W.get(p + "self_attn.q_proj.weight"), W.opt(p + "self_attn.q_proj.bias"), W.get(p + "self_attn.k_proj.weight"),
                            W.opt(p + "self_attn.k_proj.bias"), W.get(p + "self_attn.v_proj.weight"), W.opt(p + "self_attn.v_proj.bias"), W.get(p + "self_attn.o_proj.weight"),
                            W.get(p + "post_attention_layernorm.weight"), W.get(p + "mlp.gate_proj.weight"), W.get(p + "mlp.up_proj.weight"), W.get(p + "mlp.down_proj.weight")), "vvn_lm_set_layer");
    }
    bf16 *cosT = dalloc<bf16>((size_t)TAB * D, "rope"), *sinT = dalloc<bf16>((size_t)TAB * D, "rope");
    {
        // Qwen2RotaryEmbedding: inv_freq = 1 / theta^(i / D) for even i, in float32
        std::vector<float> inv(D / 2);
        for (int j = 0; j < D / 2; ++j) { const float e = (float)(2 * j) / (float)D; inv[j] = 1.0f / (float)std::pow((double)theta, (double)e); }
        ok(vvn_rope_table(cosT, sinT, TAB, D, inv.data()), "vvn_rope_table");
        if (!a.dump.empty()) { FILE* f = fopen((a.dump + "/inv_freq.f32").c_str(), "wb"); if (f) { fwrite(inv.data(), 4, inv.size(), f); fclose(f); } }
    }
    ok(vvn_lm_set_final(W.get(LMp + "norm.weight"), cosT, sinT, TAB), "vvn_lm_set_final");
    // the token head on the valid tokens (the head's weight is the embedding table), in ascending id order
    std::vector<int> valid = {tk.speech_start, tk.speech_end, tk.speech_diffusion};
    if (tk.eos >= 0) valid.push_back(tk.eos);
    std::sort(valid.begin(), valid.end());
    const int NV = (int)valid.size();
    const vvt::Tensor& emb = W.ck.get(LMp + "embed_tokens.weight");
    if (emb.dtype != "BF16" || emb.shape.size() != 2 || emb.shape[1] != H) throw std::runtime_error("turboc: unexpected embedding table");
    auto emb_row = [&](int id) -> const uint8_t* { if (id < 0 || id >= emb.shape[0]) throw std::runtime_error("turboc: token id out of range"); return emb.data + (size_t)id * H * 2; };
    bf16* Wv = dalloc<bf16>((size_t)NV * H, "valid rows");
    { std::vector<uint8_t> h((size_t)NV * H * 2); for (int i = 0; i < NV; ++i) memcpy(&h[(size_t)i * H * 2], emb_row(valid[i]), (size_t)H * 2); cu(cudaMemcpy(Wv, h.data(), h.size(), cudaMemcpyHostToDevice), "valid rows"); }

    // diffusion head
    const std::string HP = M + "prediction_head.";
    const int HI = (int)W.shape(HP + "layers.0.ffn.gate_proj.weight")[0];
    ok(vvn_diff_create(H, HI, VAE, head_layers, head_eps, 1), "vvn_diff_create");
    for (int i = 0; i < head_layers; ++i) {
        const std::string p = HP + "layers." + std::to_string(i) + ".";
        ok(vvn_diff_set_layer(i, W.get(p + "adaLN_modulation.1.weight"), W.get(p + "norm.weight"), W.get(p + "ffn.gate_proj.weight"), W.get(p + "ffn.up_proj.weight"), W.get(p + "ffn.down_proj.weight")), "vvn_diff_set_layer");
    }
    ok(vvn_diff_set_final(W.get(HP + "noisy_images_proj.weight"), W.get(HP + "cond_proj.weight"), W.get(HP + "final_layer.adaLN_modulation.1.weight"), W.get(HP + "final_layer.linear.weight")), "vvn_diff_set_final");
    const vv::Solver sol = vv::solver_tables(a.steps, train_steps);
    std::vector<void*> temb(a.steps);
    for (int k = 0; k < a.steps; ++k) {
        bf16* t = dalloc<bf16>((size_t)2 * H, "temb");
        ok(vvn_temb(sol.timesteps[k], W.get(HP + "t_embedder.mlp.0.weight"), W.get(HP + "t_embedder.mlp.2.weight"), t, H, (int)W.shape(HP + "t_embedder.mlp.0.weight")[1], 2), "vvn_temb");
        temb[k] = t;
    }

    // connectors
    struct Conn { const bf16 *w1, *b1, *nw, *w2, *b2; int cin; };
    auto conn = [&](const std::string& p) { return Conn{W.get(p + "fc1.weight"), W.get(p + "fc1.bias"), W.get(p + "norm.weight"), W.get(p + "fc2.weight"), W.get(p + "fc2.bias"), (int)W.shape(p + "fc1.weight")[1]}; };
    const Conn CA = conn(M + "acoustic_connector."), CS = conn(M + "semantic_connector.");
    auto connect = [&](const Conn& c, const bf16* x, bf16* out, int T) { ok(vvn_connector(x, out, T, c.cin, H, c.w1, c.b1, c.nw, c.w2, c.b2, 1e-6f), "vvn_connector"); };

    // ---- voices: each clip alone at its own length through the acoustic encoder, then the noise from the job's stream
    Stream rng; rng.seed = a.seed;
    const double t_model = now();
    std::vector<bf16*> vemb(nv, nullptr);
    if (nv) {
        const int CH = 8;
        Net aenc; aenc.bind(W, M + "acoustic_tokenizer.encoder.", false, CH * HOP, 1, tok_eps);
        bf16* wav = dalloc<bf16>((size_t)fmax * HOP, "voice wav"); bf16* part = dalloc<bf16>((size_t)aenc.out_len, "voice latent chunk");
        bf16* mean = dalloc<bf16>((size_t)fmax * VAE, "voice mean"); bf16* feats = dalloc<bf16>((size_t)fmax * VAE, "voice feats");
        float* z = dalloc<float>((size_t)fmax * VAE, "voice noise"); float* z0 = dalloc<float>(1, "voice scale");
        for (int v = 0; v < nv; ++v) {
            const std::vector<float>& c = clips[v]; const int n = (int)c.size(), F = frames[v];
            std::vector<uint16_t> hb(n); for (int i = 0; i < n; ++i) hb[i] = f32_to_bf16(c[i]);
            cu(cudaMemcpy(wav, hb.data(), (size_t)n * 2, cudaMemcpyHostToDevice), "voice upload");
            aenc.reset(); int got = 0;
            for (int o = 0; o < n; o += CH * HOP) {
                const int T = std::min(CH * HOP, n - o); const bool fin = o + T >= n;
                const int to = aenc.run(wav + o, T, fin, part);
                if (got + to > F) throw std::runtime_error("turboc: the encoder gave more frames than expected");
                cu(cudaMemcpy(mean + (size_t)got * VAE, part, (size_t)to * VAE * sizeof(bf16), cudaMemcpyDeviceToDevice), "voice mean"); got += to;
            }
            if (got != F) throw std::runtime_error("turboc: the encoder gave " + std::to_string(got) + " frames for " + std::to_string(n) + " samples, expected " + std::to_string(F));
            // vv_fast.row_sample: one scale per voice, then noise over [the longest voice's frames, vae_dim]
            rng.draw(z0, 1, 0); rng.draw(z, fmax * VAE, 0);
            k_voice_feats<<<GRID((size_t)F * VAE)>>>(mean, z, z0, fix_std / 0.8f, bias, scale, feats, F * VAE);
            vemb[v] = dalloc<bf16>((size_t)F * H, "voice embeddings");
            connect(CA, feats, vemb[v], F);
            dump_dev(a.dump, "voice_mean_" + std::to_string(v) + ".bf16", mean, (size_t)F * VAE * 2); dump_dev(a.dump, "voice_feats_" + std::to_string(v) + ".bf16", feats, (size_t)F * VAE * 2);
        }
        cu(cudaFree(wav), "free"); cu(cudaFree(part), "free"); cu(cudaFree(mean), "free"); cu(cudaFree(feats), "free"); cu(cudaFree(z), "free"); cu(cudaFree(z0), "free");
        W.drop(M + "acoustic_tokenizer.encoder.");
    }
    const double t_voices = now();

    // ---- the prompt's embeddings: the token table, with the voices' connector outputs at the masked positions
    bf16* E = dalloc<bf16>((size_t)L * H, "prompt embeddings");
    {
        std::vector<uint8_t> h((size_t)L * H * 2, 0);
        for (int i = 0; i < L; ++i) if (!prompt.speech_mask[i]) memcpy(&h[(size_t)i * H * 2], emb_row(prompt.ids[i]), (size_t)H * 2);
        cu(cudaMemcpy(E, h.data(), h.size(), cudaMemcpyHostToDevice), "prompt embeddings");
        int i = 0;
        for (int v = 0; v < nv; ++v) {
            while (i < L && !prompt.speech_mask[i]) ++i;
            for (int f = 0; f < frames[v]; ++f) if (i + f >= L || !prompt.speech_mask[i + f]) throw std::runtime_error("turboc: the prompt's voice positions do not match the clips");
            cu(cudaMemcpy(E + (size_t)i * H, vemb[v], (size_t)frames[v] * H * sizeof(bf16), cudaMemcpyDeviceToDevice), "voice rows"); i += frames[v];
            cu(cudaFree(vemb[v]), "free");
        }
        for (; i < L; ++i) if (prompt.speech_mask[i]) throw std::runtime_error("turboc: more voice positions in the prompt than voice frames");
    }
    dump_dev(a.dump, "prompt_embeds.bf16", E, (size_t)L * H * 2);
    if (!a.dump.empty()) { FILE* f = fopen((a.dump + "/prompt_ids.txt").c_str(), "w"); if (f) { for (int i = 0; i < L; ++i) fprintf(f, "%d %d\n", prompt.ids[i], (int)prompt.speech_mask[i]); fclose(f); } }

    // ---- the rest of the model, and the loop's buffers
    Net dec; dec.bind(W, M + "acoustic_tokenizer.decoder.", true, 1, VAE, tok_eps);
    Net senc; senc.bind(W, M + "semantic_tokenizer.encoder.", false, HOP, 1, tok_eps);
    if (dec.out_len != HOP || senc.out_len != SEM) throw std::runtime_error("turboc: unexpected tokenizer shapes");
    const int capP = L + max_steps + 1, capN = max_steps + 2;
    std::vector<void*> kptr(2 * NL), vptr(2 * NL), kP(NL), vP(NL), kN(NL), vN(NL);
    for (int i = 0; i < NL; ++i) {
        kP[i] = kptr[2 * i] = dalloc<bf16>((size_t)NKV * capP * D, "kv slab"); vP[i] = vptr[2 * i] = dalloc<bf16>((size_t)NKV * capP * D, "kv slab");
        kN[i] = kptr[2 * i + 1] = dalloc<bf16>((size_t)NKV * capN * D, "kv slab"); vN[i] = vptr[2 * i + 1] = dalloc<bf16>((size_t)NKV * capN * D, "kv slab");
    }
    bf16 *hbuf = dalloc<bf16>((size_t)MAXR * H, "hidden"), *cond = dalloc<bf16>((size_t)2 * H, "condition"), *Ecur = dalloc<bf16>((size_t)H, "step input"), *Evalid = dalloc<bf16>((size_t)NV * H, "token embeddings");
    cu(cudaMemcpy(Evalid, Wv, (size_t)NV * H * sizeof(bf16), cudaMemcpyDeviceToDevice), "token embeddings");
    bf16 *lg = dalloc<bf16>(NV, "logits"), *noise_b = dalloc<bf16>(VAE, "noise"), *lat = dalloc<bf16>(VAE, "latent"), *lat_s = dalloc<bf16>(VAE, "scaled latent"),
         *audio = dalloc<bf16>(HOP, "audio"), *sem = dalloc<bf16>(SEM, "semantic"), *ea = dalloc<bf16>(H, "acoustic embed"), *es = dalloc<bf16>(H, "semantic embed");
    float *noise = dalloc<float>(VAE, "noise"), *ud = dalloc<float>(1, "uniform");
    cu(cudaDeviceSynchronize(), "setup");
    const double t_setup = now();
    say("turboc: prompt %d tokens (%d voice frames in %d clips), up to %d steps; weights on the GPU %.2f GiB\n", L, (int)std::count(prompt.speech_mask.begin(), prompt.speech_mask.end(), 1), nv, max_steps, W.bytes / 1073741824.0);

    // ---- prefill: the language model over the whole prompt
    for (int o = 0; o < L; o += MAXR) {
        const int T = std::min(MAXR, L - o);
        ok(vvn_lm_tokens(E + (size_t)o * H, hbuf, T, kP.data(), vP.data(), capP, o, o), "vvn_lm_tokens (prefill)");
        if (o + T >= L) cu(cudaMemcpyAsync(cond, hbuf + (size_t)(T - 1) * H, (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0), "last hidden");
    }
    cu(cudaDeviceSynchronize(), "prefill");
    dump_dev(a.dump, "prefill_last.bf16", cond, (size_t)H * 2);
    const double t_prefill = now();

    // ---- the loop
    int nP = L, nN = 0, held = 0, held_n = 0, n_frames = 0, n_held = 0; bool finished = false;
    std::vector<int> tokens; std::vector<float> pcm; std::vector<float> last_chunk; std::vector<uint16_t> ab(HOP);
    FILE* tf = a.dump.empty() ? nullptr : fopen((a.dump + "/steps.txt").c_str(), "w");
    FILE* lf = a.dump.empty() ? nullptr : fopen((a.dump + "/latents.bf16").c_str(), "wb");
    const int i_start = (int)(std::find(valid.begin(), valid.end(), tk.speech_start) - valid.begin());
    std::vector<int> f_tok; std::vector<uint16_t> f_lat; const bool forced = !a.force_tokens.empty();
    if (forced) {
        std::stringstream ss(vvt::slurp(a.force_tokens)); int t; while (ss >> t) f_tok.push_back(t);
        const std::string raw = vvt::slurp(a.force_latents); f_lat.resize(raw.size() / 2); memcpy(f_lat.data(), raw.data(), f_lat.size() * 2);
        max_steps = std::min<int>(max_steps, (int)f_tok.size());
    }
    int cap2[2] = {capP, capN}, n2[2], pos2[2], ks2[2] = {0, 0};
    for (int step = 0; step < max_steps; ++step) {
        if (step > 0) {   // positive and (speculative) negative rows take the same input
            n2[0] = nP; n2[1] = nN; pos2[0] = nP; pos2[1] = nN;
            ok(vvn_lm_step(Ecur, Ecur, cond, 1, kptr.data(), vptr.data(), cap2, n2, pos2, ks2), "vvn_lm_step");
            nP += 1;
        }
        ok(vvn_linear_bf16(cond, Wv, nullptr, lg, 1, NV, H), "token head");
        float u = 0.f; uint16_t lb[16]; float lf32[16];
        if (!a.greedy) { rng.draw(ud, 1, 1); cu(cudaMemcpy(&u, ud, 4, cudaMemcpyDeviceToHost), "uniform"); }
        cu(cudaMemcpy(lb, lg, (size_t)NV * 2, cudaMemcpyDeviceToHost), "logits");
        for (int i = 0; i < NV; ++i) lf32[i] = bf16_to_f32(lb[i]);
        const int pick = vv::sample_token(lf32, NV, !a.greedy, a.temperature, a.top_p, u);
        if (pick < 0) throw std::runtime_error("turboc: the token probabilities at step " + std::to_string(step) + " are not a distribution");
        int tok = valid[pick]; bool was_held = false;
        if (forced) {   // record this step's own choice, continue with the other renderer's
            if (tf) { fprintf(tf, "%d %d %.9g %d", step, tok, u, 0); for (int i = 0; i < NV; ++i) fprintf(tf, " %.9g", lf32[i]); fprintf(tf, "\n"); }
            tok = f_tok[step];
            if (std::find(valid.begin(), valid.end(), tok) == valid.end()) throw std::runtime_error("turboc: a forced token is not a valid token");
        } else if (a.tail_hold) {   // vv_fast: a speech_end while the last 20 ms are still loud becomes one more frame
            if (tok != tk.speech_end) held = 0;
            else if (held < 6 && held_n < 18 && !last_chunk.empty() && vv::tail_loud(last_chunk.data(), (int)last_chunk.size())) { tok = tk.speech_diffusion; ++held; ++held_n; ++n_held; was_held = true; }
        }
        tokens.push_back(tok);
        if (tf && !forced) { fprintf(tf, "%d %d %.9g %d", step, tok, u, was_held ? 1 : 0); for (int i = 0; i < NV; ++i) fprintf(tf, " %.9g", lf32[i]); fprintf(tf, "\n"); }
        if (tok == tk.eos) { finished = true; break; }
        if (tok == tk.speech_end) { dec.zero(); senc.zero(); }
        if (tok == tk.speech_start) nN = 0;   // the negative side starts over: nothing before is visible again
        if (tok == tk.speech_diffusion) {
            if (step == 0) {   // the negative side's first token (speech_start, alone): there was no merged step to carry it
                ok(vvn_lm_tokens(Evalid + (size_t)i_start * H, cond + H, 1, kN.data(), vN.data(), capN, 0, 0), "vvn_lm_tokens (negative)");
            }
            nN += 1;
            rng.draw(noise, VAE, 0); k_to_bf16<<<GRID(VAE)>>>(noise, noise_b, VAE);
            ok(vvn_diff_run(cond, noise_b, lat, 1, a.steps, temb.data(), sol.coef.data(), a.cfg), "vvn_diff_run");
            if (lf) { uint16_t q[512]; cu(cudaMemcpy(q, lat, (size_t)VAE * 2, cudaMemcpyDeviceToHost), "latent"); fwrite(q, 2, VAE, lf); }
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
        } else {
            const int ti = (int)(std::find(valid.begin(), valid.end(), tok) - valid.begin());
            cu(cudaMemcpyAsync(Ecur, Evalid + (size_t)ti * H, (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0), "token embedding");
        }
    }
    cu(cudaDeviceSynchronize(), "loop");
    const double t_loop = now();
    if (tf) fclose(tf);
    if (lf) fclose(lf);
    if (pcm.empty()) throw std::runtime_error("turboc: the model produced no audio");
    vv::write_wav16(a.out, pcm.data(), pcm.size(), 24000);
    if (!a.dump.empty()) { FILE* f = fopen((a.dump + "/audio.f32").c_str(), "wb"); if (f) { fwrite(pcm.data(), 4, pcm.size(), f); fclose(f); } }
    const double audio_s = pcm.size() / 24000.0, loop_s = t_loop - t_prefill;
    say("turboc: %d steps, %d frames, %.2f s of audio%s%s\n", (int)tokens.size(), n_frames, audio_s, finished ? "" : " (STEP CAP reached: the take may be cut short)", n_held ? " (tail hold used)" : "");
    say("turboc: open %.2f s, model to GPU %.2f s, voices %.2f s, setup %.2f s, prefill %.2f s, loop %.2f s (%.1f ms per step, %.3f s per second of audio); whole run %.2f s\n",
        t_open - t_start, t_model - t_open, t_voices - t_model, t_setup - t_voices, t_prefill - t_setup, loop_s, 1000.0 * loop_s / std::max<size_t>(tokens.size(), 1), loop_s / audio_s, now() - t_start);
    printf("{\"out\": \"%s\", \"steps\": %d, \"frames\": %d, \"audio_s\": %.3f, \"finished\": %s, \"tail_held\": %d, \"prompt_tokens\": %d, \"loop_s\": %.3f, \"ms_per_step\": %.2f, \"prefill_s\": %.3f, \"voices_s\": %.3f, \"load_s\": %.3f, \"total_s\": %.3f}\n",
           a.out.c_str(), (int)tokens.size(), n_frames, audio_s, finished ? "true" : "false", n_held, L, loop_s, 1000.0 * loop_s / std::max<size_t>(tokens.size(), 1), t_prefill - t_setup, t_voices - t_model, t_model - t_start, now() - t_start);
    return finished || forced ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) { usage(); return 2; }
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
