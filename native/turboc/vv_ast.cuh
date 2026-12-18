// SPDX-License-Identifier: MIT
// vv_ast.cuh: native C++/CUDA Audio Spectrogram Transformer (MIT/ast-finetuned-audioset-10-10-0.4593) for TurboC-2 chunk G5.
// Frontend (CPU): 24 kHz -> 16 kHz polyphase Kaiser FIR (matching scipy.signal.resample_poly(x, 2, 3)) + exact
// transformers 4.51.3 numpy audio_utils.spectrogram (128 Kaldi mel bins, 1024 frames, normalized).
// Model (GPU, fp16 weights & activations with fp32 accumulation, fp32 LayerNorm & Softmax): 12-layer ViT (768, 12 heads, 3072 GELU)
// over 1214 tokens (cls + dist + 12x101 patches) -> 527 AudioSet logits -> max sigmoid over the 95 music classes.
#pragma once
#include "vv_safetensors.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace vva {

static constexpr int AST_SR_IN = 24000;
static constexpr int AST_SR_OUT = 16000;
static constexpr int AST_WIN_IN = 48000;    // 2.0 s at 24 kHz
static constexpr int AST_WIN_OUT = 32000;   // 2.0 s at 16 kHz
static constexpr int AST_NFFT = 512;
static constexpr int AST_NBINS = 257;
static constexpr int AST_NMELS = 128;
static constexpr int AST_MAX_LEN = 1024;
static constexpr int AST_H = 768;
static constexpr int AST_NH = 12;
static constexpr int AST_D = 64;
static constexpr int AST_I = 3072;
static constexpr int AST_L = 12;
static constexpr int AST_S = 1214;          // 2 + 12 * 101
static constexpr int AST_NLABELS = 527;

// Exact 95 AudioSet music class indices from vv_rollback.py (regex over MIT/ast-finetuned-audioset-10-10-0.4593 id2label minus speech set).
static constexpr int AST_MUS_IDS[] = {
    9, 20, 27, 28, 30, 32, 33, 34, 35, 92, 137, 138, 139, 140, 141, 142, 143, 144, 145, 152, 153, 154, 155, 156, 157, 158,
    162, 163, 164, 165, 167, 168, 175, 178, 184, 185, 189, 190, 195, 200, 201, 202, 203, 205, 206, 214, 216, 217, 219, 227,
    230, 233, 234, 237, 239, 240, 243, 245, 246, 247, 248, 249, 252, 253, 254, 256, 258, 259, 260, 261, 262, 264, 265, 267,
    268, 269, 270, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 355, 386, 390, 391, 393, 503, 518
};
static constexpr int AST_NMUS = (int)(sizeof(AST_MUS_IDS) / sizeof(AST_MUS_IDS[0]));

// ---- CPU frontend: Kaiser FIR 24->16 kHz resampler + exact transformers 4.51.3 Kaldi mel spectrogram ----

inline double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    const double y = 0.25 * x * x;
    for (int k = 1; k <= 30; ++k) {
        term *= y / ((double)k * (double)k);
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

struct AstFrontend {
    std::vector<double> fir;           // 61-tap Kaiser(5.0) lowpass * 2.0
    std::vector<double> hann400;       // symmetric Hann(400)
    std::vector<double> mel_w;         // [128, 257] row-major Kaldi triangular mel filterbank
    std::vector<double> fft_re, fft_im, cos_tab, sin_tab;
    std::vector<int> bitrev;

    void init() {
        if (!fir.empty()) return;
        const double PI = 3.14159265358979323846;
        // 61-tap firwin(61, 1/3, window=('kaiser', 5.0)) * 2.0
        const int ntaps = 61, half = 30;
        fir.resize(ntaps);
        const double inv_i0 = 1.0 / bessel_i0(5.0);
        double fsum = 0.0;
        for (int i = 0; i < ntaps; ++i) {
            const double m = (double)(i - half);
            const double r = m / (double)half;
            const double win = bessel_i0(5.0 * std::sqrt(std::max(0.0, 1.0 - r * r))) * inv_i0;
            const double sinc = (i == half) ? (1.0 / 3.0) : std::sin(PI * m / 3.0) / (PI * m);
            fir[i] = sinc * win;
            fsum += fir[i];
        }
        for (int i = 0; i < ntaps; ++i) fir[i] *= (2.0 / fsum);

        // Symmetric Hann(400), matching np.hanning(400) / window_function(400, "hann", periodic=False)
        hann400.resize(400);
        for (int i = 0; i < 400; ++i) hann400[i] = 0.5 - 0.5 * std::cos(2.0 * PI * i / 399.0);

        // Kaldi mel filterbank: 257 bins (0..8000 Hz), 128 filters (20..8000 Hz), triangularize_in_mel_space=True, norm=None
        auto hz2mel = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
        std::vector<double> fft_mels(AST_NBINS);
        for (int k = 0; k < AST_NBINS; ++k) fft_mels[k] = hz2mel((double)k * 8000.0 / 256.0);
        const double m_lo = hz2mel(20.0), m_hi = hz2mel(8000.0);
        std::vector<double> f_mels(AST_NMELS + 2);
        for (int m = 0; m < AST_NMELS + 2; ++m) f_mels[m] = m_lo + (double)m * (m_hi - m_lo) / (double)(AST_NMELS + 1);
        mel_w.assign(AST_NMELS * AST_NBINS, 0.0);
        for (int m = 0; m < AST_NMELS; ++m) {
            const double a = f_mels[m], b = f_mels[m + 1], c = f_mels[m + 2];
            for (int k = 0; k < AST_NBINS; ++k) {
                const double fm = fft_mels[k];
                const double down = (fm - a) / (b - a);
                const double up = (c - fm) / (c - b);
                mel_w[(size_t)m * AST_NBINS + k] = std::max(0.0, std::min(down, up));
            }
        }

        // Radix-2 512-point FFT tables
        bitrev.resize(AST_NFFT);
        for (int i = 0; i < AST_NFFT; ++i) {
            int r = 0, v = i;
            for (int b = 0; b < 9; ++b) { r = (r << 1) | (v & 1); v >>= 1; }
            bitrev[i] = r;
        }
        cos_tab.resize(AST_NFFT / 2); sin_tab.resize(AST_NFFT / 2);
        for (int k = 0; k < AST_NFFT / 2; ++k) {
            const double ang = -2.0 * PI * k / (double)AST_NFFT;
            cos_tab[k] = std::cos(ang); sin_tab[k] = std::sin(ang);
        }
        fft_re.resize(AST_NFFT); fft_im.resize(AST_NFFT);
    }

    void fft512(const double* x, double* out_re, double* out_im) const {
        for (int i = 0; i < AST_NFFT; ++i) { out_re[bitrev[i]] = x[i]; out_im[bitrev[i]] = 0.0; }
        for (int len = 2; len <= AST_NFFT; len <<= 1) {
            const int half = len >> 1, step = AST_NFFT / len;
            for (int i = 0; i < AST_NFFT; i += len) {
                for (int j = 0; j < half; ++j) {
                    const double wr = cos_tab[j * step], wi = sin_tab[j * step];
                    const double vr = out_re[i + j + half], vi = out_im[i + j + half];
                    const double tr = wr * vr - wi * vi, ti = wr * vi + wi * vr;
                    out_re[i + j + half] = out_re[i + j] - tr;
                    out_im[i + j + half] = out_im[i + j] - ti;
                    out_re[i + j] += tr;
                    out_im[i + j] += ti;
                }
            }
        }
    }

    // Resample 24 kHz float32 audio [n24] -> 16 kHz float32 [n16], matching scipy.signal.resample_poly(x, 2, 3).astype(np.float32)
    void resample_24_to_16(const float* x24, int n24, std::vector<float>& y16) const {
        const int n16 = (n24 * 2 + 2) / 3;
        y16.resize(n16);
        const int half = 30;  // filter delay in upsampled samples; output offset = 10
        for (int m = 0; m < n16; ++m) {
            const int u = 3 * m + half;   // index in the 2x-upsampled signal
            // upfirdn(h, x, up=2, down=3): sum_k h[u - 2*k] * x[k] where 0 <= u - 2*k < 61
            int k_lo = (u - 60 + 1) / 2; if (u - 60 < 0) k_lo = 0;
            int k_hi = u / 2; if (k_hi >= n24) k_hi = n24 - 1;
            double acc = 0.0;
            for (int k = k_lo; k <= k_hi; ++k) acc += fir[u - 2 * k] * (double)x24[k];
            y16[m] = (float)acc;
        }
    }

    // Compute normalized [1024, 128] float32 mel spectrogram matching ASTFeatureExtractor (numpy backend)
    void spectrogram(const float* x16, int n16, std::vector<float>& spec) {
        spec.assign((size_t)AST_MAX_LEN * AST_NMELS, 0.0f);
        const int nframes = (n16 >= 400) ? (1 + (n16 - 400) / 160) : 0;
        const int use_frames = std::min(nframes, AST_MAX_LEN);
        double buf[AST_NFFT], pow_spec[AST_NBINS];
        for (int f = 0; f < use_frames; ++f) {
            const float* src = x16 + f * 160;
            double mean = 0.0;
            for (int j = 0; j < 400; ++j) { buf[j] = (double)src[j]; mean += buf[j]; }
            mean /= 400.0;
            for (int j = 0; j < 400; ++j) buf[j] -= mean;
            // Pre-emphasis: buf[1..399] -= 0.97 * buf[0..398]; buf[0] *= 0.03
            for (int j = 399; j >= 1; --j) buf[j] -= 0.97 * buf[j - 1];
            buf[0] *= 0.03;
            for (int j = 0; j < 400; ++j) buf[j] *= hann400[j];
            for (int j = 400; j < AST_NFFT; ++j) buf[j] = 0.0;
            fft512(buf, fft_re.data(), fft_im.data());
            for (int k = 0; k < AST_NBINS; ++k) {
                const double re = (double)(float)fft_re[k];
                const double im = (double)(float)fft_im[k];
                pow_spec[k] = re * re + im * im;
            }
            float* dst = spec.data() + (size_t)f * AST_NMELS;
            for (int m = 0; m < AST_NMELS; ++m) {
                const double* mw = mel_w.data() + (size_t)m * AST_NBINS;
                double acc = 0.0;
                for (int k = 0; k < AST_NBINS; ++k) acc += mw[k] * pow_spec[k];
                if (acc < 1.192092955078125e-7) acc = 1.192092955078125e-7;
                dst[m] = (float)std::log(acc);
            }
        }
        // Normalize (including zero-padded tail rows): (x + 4.2677393) / (2 * 4.5689974)
        const float mean_val = -4.2677393f, inv_2std = 1.0f / (2.0f * 4.5689974f);
        for (size_t i = 0; i < spec.size(); ++i) spec[i] = (spec[i] - mean_val) * inv_2std;
    }
};

// ---- CUDA kernels for fp16 AST ViT ----

static inline __device__ float h2f(__half v) { return __half2float(v); }
static inline __device__ __half f2h(float v) { return __float2half(v); }

// Extract 12x101=1212 patches of 16x16 from spec[1024, 128] (transposed view [128, 1024], stride 10x10) into patches[1212, 256] fp16
__global__ void k_ast_patches(const float* __restrict__ spec, __half* __restrict__ patches) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1212 * 256) return;
    const int p = idx / 256, e = idx % 256;
    const int fi = p / 101, ti = p % 101;
    const int df = e / 16, dt = e % 16;
    const int t = ti * 10 + dt, f = fi * 10 + df;
    patches[idx] = f2h(spec[t * 128 + f]);
}

// Assemble x[1214, 768] = [cls; dist; proj + proj_bias] + pos_emb
__global__ void k_ast_embed(const __half* __restrict__ proj, const __half* __restrict__ pbias,
                            const __half* __restrict__ cls, const __half* __restrict__ dist,
                            const __half* __restrict__ pos, __half* __restrict__ x) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= AST_S * AST_H) return;
    const int s = idx / AST_H, h = idx % AST_H;
    float v;
    if (s == 0) v = h2f(cls[h]);
    else if (s == 1) v = h2f(dist[h]);
    else v = h2f(proj[(s - 2) * AST_H + h]) + h2f(pbias[h]);
    x[idx] = f2h(v + h2f(pos[idx]));
}

// LayerNorm over H=768 in fp32 (eps=1e-12), output fp16. One block (256 threads) per row.
__global__ void k_ast_ln(const __half* __restrict__ in, const __half* __restrict__ w, const __half* __restrict__ b,
                         __half* __restrict__ out, int rows, float eps) {
    __shared__ float sh[256];
    const int r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    const __half* x = in + (size_t)r * AST_H;
    float sum = 0.f;
    for (int i = tid; i < AST_H; i += 256) sum += h2f(x[i]);
    sh[tid] = sum; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float mean = sh[0] / (float)AST_H; __syncthreads();
    float var = 0.f;
    for (int i = tid; i < AST_H; i += 256) { float d = h2f(x[i]) - mean; var += d * d; }
    sh[tid] = var; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float inv = rsqrtf(sh[0] / (float)AST_H + eps);
    __half* y = out + (size_t)r * AST_H;
    for (int i = tid; i < AST_H; i += 256) {
        float nv = (h2f(x[i]) - mean) * inv;
        y[i] = f2h(nv * h2f(w[i]) + h2f(b[i]));
    }
}

// Add bias and transpose [S, H] -> [Nh, S, D]
__global__ void k_ast_add_transpose(const __half* __restrict__ in, const __half* __restrict__ bias, __half* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= AST_S * AST_H) return;
    const int s = idx / AST_H, c = idx % AST_H;
    const int h = c / AST_D, d = c % AST_D;
    out[(h * AST_S + s) * AST_D + d] = f2h(h2f(in[idx]) + h2f(bias[c]));
}

// Softmax over last dim (S=1214) of scores[12, 1214, 1214] (fp32) -> probs[12, 1214, 1214] (fp16). One block (256 threads) per row.
__global__ void k_ast_softmax(const float* __restrict__ sc, __half* __restrict__ pr) {
    __shared__ float sh[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* s = sc + (size_t)row * AST_S;
    float m = -INFINITY;
    for (int j = tid; j < AST_S; j += 256) m = fmaxf(m, s[j]);
    sh[tid] = m; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] = fmaxf(sh[tid], sh[tid + o]); __syncthreads(); }
    m = sh[0]; __syncthreads();
    float sum = 0.f;
    for (int j = tid; j < AST_S; j += 256) sum += expf(s[j] - m);
    sh[tid] = sum; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float inv = 1.f / sh[0];
    __half* p = pr + (size_t)row * AST_S;
    for (int j = tid; j < AST_S; j += 256) p[j] = f2h(expf(s[j] - m) * inv);
}

// Transpose [Nh, S, D] -> [S, H]
__global__ void k_ast_merge_heads(const __half* __restrict__ in, __half* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= AST_S * AST_H) return;
    const int s = idx / AST_H, c = idx % AST_H;
    const int h = c / AST_D, d = c % AST_D;
    out[idx] = in[(h * AST_S + s) * AST_D + d];
}

// x[i] += y[i] + bias[i % H]
__global__ void k_ast_bias_resid(__half* __restrict__ x, const __half* __restrict__ y, const __half* __restrict__ b, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = f2h(h2f(x[i]) + h2f(y[i]) + h2f(b[i % AST_H]));
}

// y[i] = gelu(y[i] + bias[i % I]) (exact erf GELU)
__global__ void k_ast_bias_gelu(__half* __restrict__ y, const __half* __restrict__ b, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = h2f(y[i]) + h2f(b[i % AST_I]);
    y[i] = f2h(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
}

// Pool tokens 0 and 1: out[h] = 0.5 * (x[0, h] + x[1, h])
__global__ void k_ast_pool(const __half* __restrict__ x, __half* __restrict__ out) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h < AST_H) out[h] = f2h(0.5f * (h2f(x[h]) + h2f(x[AST_H + h])));
}

struct AstLayerW {
    __half *ln1_w, *ln1_b, *wq, *bq, *wk, *bk, *wv, *bv, *wo, *bo;
    __half *ln2_w, *ln2_b, *wi, *bi, *wd, *bd;
};

class AstEngine {
public:
    AstEngine() = default;
    AstEngine(const AstEngine&) = delete;
    AstEngine& operator=(const AstEngine&) = delete;
    ~AstEngine() { free_all(); }

    bool ready() const { return ready_; }

    void load(const std::string& dir, cublasHandle_t blas) {
        if (ready_) return;
        fe_.init();
        blas_ = blas;
        vvt::Checkpoint ck; ck.open(dir);
        auto up = [&](const std::string& name) -> __half* {
            const vvt::Tensor& t = ck.get(name);
            const size_t n = (size_t)t.numel();
            std::vector<__half> h(n);
            if (t.dtype == "F32") {
                const float* src = (const float*)t.data;
                for (size_t i = 0; i < n; ++i) h[i] = __float2half(src[i]);
            } else if (t.dtype == "F16") {
                memcpy(h.data(), t.data, n * sizeof(__half));
            } else {
                throw std::runtime_error("vv_ast: unsupported dtype " + t.dtype + " for " + name);
            }
            __half* dev = nullptr;
            cudaError_t e = cudaMalloc(&dev, n * sizeof(__half));
            if (e != cudaSuccess) throw std::runtime_error("vv_ast: cudaMalloc failed");
            e = cudaMemcpy(dev, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { cudaFree(dev); throw std::runtime_error("vv_ast: cudaMemcpy failed"); }
            allocs_.push_back(dev);
            return dev;
        };
        const std::string P = "audio_spectrogram_transformer.";
        cls_ = up(P + "embeddings.cls_token");
        dist_ = up(P + "embeddings.distillation_token");
        pos_ = up(P + "embeddings.position_embeddings");
        proj_w_ = up(P + "embeddings.patch_embeddings.projection.weight");
        proj_b_ = up(P + "embeddings.patch_embeddings.projection.bias");
        for (int i = 0; i < AST_L; ++i) {
            const std::string L = P + "encoder.layer." + std::to_string(i) + ".";
            AstLayerW& w = layers_[i];
            w.ln1_w = up(L + "layernorm_before.weight"); w.ln1_b = up(L + "layernorm_before.bias");
            w.wq = up(L + "attention.attention.query.weight"); w.bq = up(L + "attention.attention.query.bias");
            w.wk = up(L + "attention.attention.key.weight");   w.bk = up(L + "attention.attention.key.bias");
            w.wv = up(L + "attention.attention.value.weight"); w.bv = up(L + "attention.attention.value.bias");
            w.wo = up(L + "attention.output.dense.weight");    w.bo = up(L + "attention.output.dense.bias");
            w.ln2_w = up(L + "layernorm_after.weight"); w.ln2_b = up(L + "layernorm_after.bias");
            w.wi = up(L + "intermediate.dense.weight"); w.bi = up(L + "intermediate.dense.bias");
            w.wd = up(L + "output.dense.weight");       w.bd = up(L + "output.dense.bias");
        }
        ln_f_w_ = up(P + "layernorm.weight"); ln_f_b_ = up(P + "layernorm.bias");
        cls_ln_w_ = up("classifier.layernorm.weight"); cls_ln_b_ = up("classifier.layernorm.bias");
        cls_w_ = up("classifier.dense.weight");
        // Keep classifier bias in fp32 on host
        {
            const vvt::Tensor& tb = ck.get("classifier.dense.bias");
            cls_b_host_.resize(AST_NLABELS);
            if (tb.dtype == "F32") memcpy(cls_b_host_.data(), tb.data, AST_NLABELS * sizeof(float));
            else {
                const __half* src = (const __half*)tb.data;
                for (int i = 0; i < AST_NLABELS; ++i) cls_b_host_[i] = __half2float(src[i]);
            }
        }
        // Scratch buffers
        auto mal = [&](auto** ptr, size_t n) {
            cudaError_t e = cudaMalloc(ptr, n * sizeof(**ptr));
            if (e != cudaSuccess) throw std::runtime_error("vv_ast: scratch cudaMalloc failed");
            allocs_.push_back(*ptr);
        };
        mal(&d_spec_, (size_t)AST_MAX_LEN * AST_NMELS);
        mal(&d_patches_, (size_t)1212 * 256);
        mal(&d_x_, (size_t)AST_S * AST_H);
        mal(&d_nx_, (size_t)AST_S * AST_H);
        mal(&d_tmp_, (size_t)AST_S * AST_H);
        mal(&d_qh_, (size_t)AST_S * AST_H);
        mal(&d_kh_, (size_t)AST_S * AST_H);
        mal(&d_vh_, (size_t)AST_S * AST_H);
        mal(&d_ctx_, (size_t)AST_S * AST_H);
        mal(&d_sc_, (size_t)AST_NH * AST_S * AST_S);
        mal(&d_pr_, (size_t)AST_NH * AST_S * AST_S);
        mal(&d_mlp_, (size_t)AST_S * AST_I);
        mal(&d_pool_, (size_t)AST_H);
        mal(&d_logits_, (size_t)AST_NLABELS);
        ready_ = true;
    }

    // Score a 24 kHz float32 audio window (normally 48,000 samples = 2.0 s). Returns max sigmoid over the 95 music classes.
    double score(const float* x24, int n24, std::vector<float>* out_spec = nullptr, std::vector<float>* out_y16 = nullptr) {
        if (!ready_) throw std::runtime_error("vv_ast: engine not loaded");
        std::vector<float> y16, spec;
        fe_.resample_24_to_16(x24, n24, y16);
        fe_.spectrogram(y16.data(), (int)y16.size(), spec);
        if (out_y16) *out_y16 = y16;
        if (out_spec) *out_spec = spec;
        return score_spec(spec.data());
    }

    double score_spec(const float* spec_1024x128) {
        auto ck_cu = [](cudaError_t e, const char* w) { if (e != cudaSuccess) throw std::runtime_error(std::string("vv_ast CUDA ") + w + ": " + cudaGetErrorString(e)); };
        auto ck_bl = [](cublasStatus_t s, const char* w) { if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("vv_ast cuBLAS ") + w + ": " + std::to_string((int)s)); };
        auto gemm = [&](const __half* A, const __half* W, __half* C, int M, int N, int K) {
            const float a = 1.0f, b = 0.0f;
            ck_bl(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, W, CUDA_R_16F, K, A, CUDA_R_16F, K,
                               &b, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm");
        };
        auto grid = [](size_t n) -> unsigned { return (unsigned)((n + 255) / 256); };

        ck_cu(cudaMemcpyAsync(d_spec_, spec_1024x128, (size_t)AST_MAX_LEN * AST_NMELS * sizeof(float), cudaMemcpyHostToDevice, 0), "H2D spec");
        k_ast_patches<<<grid(1212 * 256), 256>>>(d_spec_, d_patches_);
        gemm(d_patches_, proj_w_, d_tmp_, 1212, AST_H, 256);
        k_ast_embed<<<grid(AST_S * AST_H), 256>>>(d_tmp_, proj_b_, cls_, dist_, pos_, d_x_);

        const float attn_scale = 1.0f / std::sqrt((float)AST_D);
        const float one = 1.0f, zero = 0.0f;
        for (int i = 0; i < AST_L; ++i) {
            const AstLayerW& w = layers_[i];
            k_ast_ln<<<AST_S, 256>>>(d_x_, w.ln1_w, w.ln1_b, d_nx_, AST_S, 1e-12f);
            gemm(d_nx_, w.wq, d_tmp_, AST_S, AST_H, AST_H);
            k_ast_add_transpose<<<grid(AST_S * AST_H), 256>>>(d_tmp_, w.bq, d_qh_);
            gemm(d_nx_, w.wk, d_tmp_, AST_S, AST_H, AST_H);
            k_ast_add_transpose<<<grid(AST_S * AST_H), 256>>>(d_tmp_, w.bk, d_kh_);
            gemm(d_nx_, w.wv, d_tmp_, AST_S, AST_H, AST_H);
            k_ast_add_transpose<<<grid(AST_S * AST_H), 256>>>(d_tmp_, w.bv, d_vh_);

            ck_bl(cublasGemmStridedBatchedEx(
                blas_, CUBLAS_OP_T, CUBLAS_OP_N, AST_S, AST_S, AST_D, &attn_scale,
                d_kh_, CUDA_R_16F, AST_D, (long long)AST_S * AST_D,
                d_qh_, CUDA_R_16F, AST_D, (long long)AST_S * AST_D,
                &zero, d_sc_, CUDA_R_32F, AST_S, (long long)AST_S * AST_S,
                AST_NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "qk");

            k_ast_softmax<<<AST_NH * AST_S, 256>>>(d_sc_, d_pr_);

            ck_bl(cublasGemmStridedBatchedEx(
                blas_, CUBLAS_OP_N, CUBLAS_OP_N, AST_D, AST_S, AST_S, &one,
                d_vh_, CUDA_R_16F, AST_D, (long long)AST_S * AST_D,
                d_pr_, CUDA_R_16F, AST_S, (long long)AST_S * AST_S,
                &zero, d_ctx_, CUDA_R_16F, AST_D, (long long)AST_S * AST_D,
                AST_NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "pv");

            k_ast_merge_heads<<<grid(AST_S * AST_H), 256>>>(d_ctx_, d_nx_);
            gemm(d_nx_, w.wo, d_tmp_, AST_S, AST_H, AST_H);
            k_ast_bias_resid<<<grid(AST_S * AST_H), 256>>>(d_x_, d_tmp_, w.bo, AST_S * AST_H);

            k_ast_ln<<<AST_S, 256>>>(d_x_, w.ln2_w, w.ln2_b, d_nx_, AST_S, 1e-12f);
            gemm(d_nx_, w.wi, d_mlp_, AST_S, AST_I, AST_H);
            k_ast_bias_gelu<<<grid(AST_S * AST_I), 256>>>(d_mlp_, w.bi, AST_S * AST_I);
            gemm(d_mlp_, w.wd, d_tmp_, AST_S, AST_H, AST_I);
            k_ast_bias_resid<<<grid(AST_S * AST_H), 256>>>(d_x_, d_tmp_, w.bd, AST_S * AST_H);
        }

        // Final LayerNorm on tokens 0 and 1, average, classifier LayerNorm, classifier linear -> fp32 logits
        k_ast_ln<<<2, 256>>>(d_x_, ln_f_w_, ln_f_b_, d_nx_, 2, 1e-12f);
        k_ast_pool<<<grid(AST_H), 256>>>(d_nx_, d_tmp_);
        k_ast_ln<<<1, 256>>>(d_tmp_, cls_ln_w_, cls_ln_b_, d_pool_, 1, 1e-12f);
        ck_bl(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, AST_NLABELS, 1, AST_H, &one,
                           cls_w_, CUDA_R_16F, AST_H, d_pool_, CUDA_R_16F, AST_H,
                           &zero, d_logits_, CUDA_R_32F, AST_NLABELS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cls");

        float logits[AST_NLABELS];
        ck_cu(cudaMemcpy(logits, d_logits_, AST_NLABELS * sizeof(float), cudaMemcpyDeviceToHost), "D2H logits");
        double best = 0.0;
        for (int i = 0; i < AST_NMUS; ++i) {
            const int id = AST_MUS_IDS[i];
            const double lg = (double)logits[id] + (double)cls_b_host_[id];
            const double p = 1.0 / (1.0 + std::exp(-lg));
            if (p > best) best = p;
        }
        return best;
    }

private:
    bool ready_ = false;
    cublasHandle_t blas_ = nullptr;
    AstFrontend fe_;
    AstLayerW layers_[AST_L];
    __half *cls_ = nullptr, *dist_ = nullptr, *pos_ = nullptr, *proj_w_ = nullptr, *proj_b_ = nullptr;
    __half *ln_f_w_ = nullptr, *ln_f_b_ = nullptr, *cls_ln_w_ = nullptr, *cls_ln_b_ = nullptr, *cls_w_ = nullptr;
    std::vector<float> cls_b_host_;
    float *d_spec_ = nullptr, *d_sc_ = nullptr, *d_logits_ = nullptr;
    __half *d_patches_ = nullptr, *d_x_ = nullptr, *d_nx_ = nullptr, *d_tmp_ = nullptr;
    __half *d_qh_ = nullptr, *d_kh_ = nullptr, *d_vh_ = nullptr, *d_ctx_ = nullptr, *d_pr_ = nullptr, *d_mlp_ = nullptr, *d_pool_ = nullptr;
    std::vector<void*> allocs_;

    void free_all() {
        for (void* p : allocs_) cudaFree(p);
        allocs_.clear();
        ready_ = false;
    }
};

}  // namespace vva
