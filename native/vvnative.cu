// SPDX-License-Identifier: MIT
// vvnative: native pieces of the VibeVoice-turbo decode step, loaded into the Python process (ctypes) and run on
// PyTorch's own CUDA context and memory. Weight, cache, input and output pointers are device pointers owned by torch
// tensors; the library copies none of them and keeps only its own small scratch buffers.
//   N0  vvn_linear_bf16: one linear layer (toolchain proof).
//   N1  vvn_lm_*: the Qwen2 language model's decode step for one new token per row, positive rows then negative rows,
//       reading and writing the key/value slabs of vv_fast.SlabCache in place.
//   N2  vvn_diff_*: the diffusion head's sampling loop for one frame (condition projection, S head passes on
//       [conditioned; unconditioned] rows, classifier-free guidance, and the solver step as per-step coefficients).
//   N3  vvn_net_*: the streaming convolution networks of the tokenizers (acoustic decoder, semantic encoder) for one
//       frame of one row: dense causal convolutions, transposed convolutions and ConvNeXt-style blocks, with each
//       layer's streaming state read from the caller's tensors and written to fresh ones.
// Rounding follows torch's bf16 path where it is cheap to (norm, bias, RoPE, residual, MLP); attention runs in fp32.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "turboc/vv_loop.hpp"

typedef __nv_bfloat16 bf16;
static cublasHandle_t g_blas = nullptr;
static inline __device__ float b2f(bf16 v) { return __bfloat162float(v); }
static inline __device__ bf16 f2b(float v) { return __float2bfloat16(v); }
static inline __device__ float rnd(float v) { return __bfloat162float(__float2bfloat16(v)); }   // round to bf16, as torch does after each bf16 op

__global__ void vvn_add_bias_bf16(bf16* __restrict__ y, const bf16* __restrict__ bias, int total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = f2b(b2f(y[i]) + b2f(bias[i % n]));
}

// Qwen2RMSNorm: fp32 norm, rounded to bf16, times the bf16 weight. One block per row.
__global__ void k_rmsnorm(const bf16* __restrict__ in, const bf16* __restrict__ w, bf16* __restrict__ out, int H, float eps) {
    __shared__ float sh[256];
    const int r = blockIdx.x, tid = threadIdx.x;
    const bf16* x = in + (size_t)r * H;
    float s = 0.f;
    for (int i = tid; i < H; i += 256) { float v = b2f(x[i]); s += v * v; }
    sh[tid] = s; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float inv = rsqrtf(sh[0] / (float)H + eps);
    bf16* y = out + (size_t)r * H;
    for (int i = tid; i < H; i += 256) { const float nv = rnd(b2f(x[i]) * inv); y[i] = w ? f2b(b2f(w[i]) * nv) : f2b(nv); }   // w null: no weight
}

// After the q, k, v GEMMs (fp32): add the biases, apply RoPE to q and k, write k and v into the slabs at index n of
// each row's side, leave the rotated q in fp32 (holding bf16-rounded values). Rows [0, B) are positive, [B, 2B) negative.
__global__ void k_qkv_post(const float* __restrict__ fq, const float* __restrict__ fk, const float* __restrict__ fv,
                           const bf16* __restrict__ bq, const bf16* __restrict__ bk, const bf16* __restrict__ bv,
                           const bf16* __restrict__ cosP, const bf16* __restrict__ sinP, const bf16* __restrict__ cosN, const bf16* __restrict__ sinN,
                           bf16* __restrict__ kP, bf16* __restrict__ vP, bf16* __restrict__ kN, bf16* __restrict__ vN,
                           float* __restrict__ qf, int B, int H, int KV, int D, int Hkv, int capP, int capN, int nP, int nN) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int R = 2 * B;
    if (idx >= R * H) return;
    const int r = idx / H, e = idx % H, d = e % D, half = D / 2;
    const bool neg = r >= B;
    const bf16* cs = neg ? cosN : cosP; const bf16* sn = neg ? sinN : sinP;
    const float c = b2f(cs[d]), s = b2f(sn[d]);
    const int ep = d < half ? e + half : e - half;      // rotate_half: (-x2, x1)
    {
        float a = rnd(fq[(size_t)r * H + e] + (bq ? b2f(bq[e]) : 0.f));
        float p = rnd(fq[(size_t)r * H + ep] + (bq ? b2f(bq[ep]) : 0.f));
        float rot = d < half ? -p : p;
        qf[(size_t)r * H + e] = rnd(rnd(a * c) + rnd(rot * s));
    }
    if (e < KV) {
        const int hk = e / D, b = neg ? r - B : r, cap = neg ? capN : capP, n = neg ? nN : nP;
        const size_t off = ((size_t)(b * Hkv + hk) * cap + n) * D + d;
        float a = rnd(fk[(size_t)r * KV + e] + (bk ? b2f(bk[e]) : 0.f));
        float p = rnd(fk[(size_t)r * KV + ep] + (bk ? b2f(bk[ep]) : 0.f));
        float rot = d < half ? -p : p;
        (neg ? kN : kP)[off] = f2b(rnd(a * c) + rnd(rot * s));
        (neg ? vN : vP)[off] = f2b(fv[(size_t)r * KV + e] + (bv ? b2f(bv[e]) : 0.f));
    }
}

// scores[rh, j] = scale * q[rh] . k[side row, kv head, j]; one thread per (row-head, key). Lmax = keys of the longer side.
__global__ void k_attn_scores(const float* __restrict__ qf, const bf16* __restrict__ kP, const bf16* __restrict__ kN, float* __restrict__ sc,
                              int B, int H, int D, int Hq, int Hkv, int capP, int capN, int LP, int LN, int Lmax, float scale, int s0P, int s0N) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int RH = 2 * B * Hq;
    if (idx >= (size_t)RH * Lmax) return;
    const int rh = (int)(idx / Lmax), j = (int)(idx % Lmax);
    const int r = rh / Hq, hq = rh % Hq, hk = hq / (Hq / Hkv);
    const bool neg = r >= B;
    if (j >= (neg ? LN : LP) || j < (neg ? s0N : s0P)) return;   // keys before s0 are masked out (the negative side after a restart)
    const int b = neg ? r - B : r, cap = neg ? capN : capP;
    const bf16* k = (neg ? kN : kP) + ((size_t)(b * Hkv + hk) * cap + j) * D;
    const float* q = qf + (size_t)r * H + (size_t)hq * D;
    float acc = 0.f;
    for (int d = 0; d < D; ++d) acc = fmaf(q[d], b2f(k[d]), acc);
    sc[idx] = acc * scale;
}

// softmax over each row-head's keys, in place. One block per row-head.
__global__ void k_attn_softmax(float* __restrict__ sc, int B, int Hq, int LP, int LN, int Lmax, int s0P, int s0N) {
    __shared__ float sh[256];
    const int rh = blockIdx.x, tid = threadIdx.x;
    const bool neg = (rh / Hq) >= B;
    const int L = (neg ? LN : LP) - (neg ? s0N : s0P);          // the visible keys are [s0, L)
    float* s = sc + (size_t)rh * Lmax + (neg ? s0N : s0P);
    float m = -INFINITY;
    for (int j = tid; j < L; j += 256) m = fmaxf(m, s[j]);
    sh[tid] = m; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] = fmaxf(sh[tid], sh[tid + o]); __syncthreads(); }
    m = sh[0]; __syncthreads();
    float t = 0.f;
    for (int j = tid; j < L; j += 256) { float e = expf(s[j] - m); s[j] = e; t += e; }
    sh[tid] = t; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float inv = 1.f / sh[0];
    for (int j = tid; j < L; j += 256) s[j] *= inv;
}

// The weighted sum out[r, hq*D + d] = sum_j p[rh, j] * v[side row, kv head, j, d] in two kernels, so that a long cache is
// summed by many threads: partial sums over chunks of ACH keys, one thread per (row-head, chunk, d), then the chunks added up.
#define ACH 256
__global__ void k_attn_part(const float* __restrict__ sc, const bf16* __restrict__ vP, const bf16* __restrict__ vN, float* __restrict__ part,
                            int B, int D, int Hq, int Hkv, int capP, int capN, int LP, int LN, int Lmax, int s0P, int s0N, int nC) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int RH = 2 * B * Hq;
    if (idx >= (size_t)RH * nC * D) return;
    const int d = (int)(idx % D), c = (int)((idx / D) % nC), rh = (int)(idx / ((size_t)D * nC));
    const int r = rh / Hq, hq = rh % Hq, hk = hq / (Hq / Hkv);
    const bool neg = r >= B;
    const int L = neg ? LN : LP, s0 = neg ? s0N : s0P, b = neg ? r - B : r, cap = neg ? capN : capP;
    const int j0 = max(s0, c * ACH), j1 = min(L, (c + 1) * ACH);
    const bf16* v = (neg ? vN : vP) + (size_t)(b * Hkv + hk) * cap * D + d;
    const float* p = sc + (size_t)rh * Lmax;
    float acc = 0.f;
    for (int j = j0; j < j1; ++j) acc = fmaf(p[j], b2f(v[(size_t)j * D]), acc);
    part[idx] = acc;
}
__global__ void k_attn_fin(const float* __restrict__ part, bf16* __restrict__ out, int RH, int nC, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= RH * D) return;
    const int rh = idx / D, d = idx % D;
    const float* q = part + ((size_t)rh * nC) * D + d;
    float acc = 0.f;
    for (int c = 0; c < nC; ++c) acc += q[(size_t)c * D];
    out[idx] = f2b(acc);   // rh * D + d is r * H + hq * D + d
}

// h = h + round(f): the residual add after o_proj and down_proj (both without a bias in Qwen2).
__global__ void k_resid(bf16* __restrict__ h, const float* __restrict__ f, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) h[i] = f2b(b2f(h[i]) + rnd(f[i]));
}

// act = silu(gate) * up, with torch's rounding after each op.
__global__ void k_silu_mul(const float* __restrict__ fg, const float* __restrict__ fu, bf16* __restrict__ act, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = rnd(fg[i]);
    act[i] = f2b(rnd(g / (1.f + expf(-g))) * rnd(fu[i]));
}

// ---- T4 kernels: T new tokens of ONE side in one call (the prompt's prefill): causal among themselves, every earlier key
// visible. Row r of the call is the token at position pos0 + r and slab index n + r. Same arithmetic as the step's kernels. ----
__global__ void k_qkv_seq(const float* __restrict__ fq, const float* __restrict__ fk, const float* __restrict__ fv,
                          const bf16* __restrict__ bq, const bf16* __restrict__ bk, const bf16* __restrict__ bv,
                          const bf16* __restrict__ cosT, const bf16* __restrict__ sinT, bf16* __restrict__ kS, bf16* __restrict__ vS,
                          bf16* __restrict__ qb, int T, int H, int KV, int D, int Hkv, int G, int cap, int n, int pos0) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int r = idx / H, e = idx % H, d = e % D, half = D / 2;
    const float c = b2f(cosT[(size_t)(pos0 + r) * D + d]), s = b2f(sinT[(size_t)(pos0 + r) * D + d]);
    const int ep = d < half ? e + half : e - half;
    {   // the rotated q, packed for the GEMM: [kv head][token * G + head within the group][D] (bf16 holds it exactly: torch's q is bf16)
        float a = rnd(fq[(size_t)r * H + e] + (bq ? b2f(bq[e]) : 0.f));
        float p = rnd(fq[(size_t)r * H + ep] + (bq ? b2f(bq[ep]) : 0.f));
        float rot = d < half ? -p : p;
        const int hq = e / D, hk = hq / G, g = hq % G;
        qb[(((size_t)hk * T + r) * G + g) * D + d] = f2b(rnd(a * c) + rnd(rot * s));
    }
    if (e < KV) {
        const int hk = e / D;
        const size_t off = ((size_t)hk * cap + n + r) * D + d;
        float a = rnd(fk[(size_t)r * KV + e] + (bk ? b2f(bk[e]) : 0.f));
        float p = rnd(fk[(size_t)r * KV + ep] + (bk ? b2f(bk[ep]) : 0.f));
        float rot = d < half ? -p : p;
        kS[off] = f2b(rnd(a * c) + rnd(rot * s));
        vS[off] = f2b(fv[(size_t)r * KV + e] + (bv ? b2f(bv[e]) : 0.f));
    }
}
// One row (kv head, token t, head g) of the scores [rows][Lmax] (fp32, unscaled): softmax over the keys j <= n + t of
// scale * score, in place and in fp32 (torch rounds its attention weights to bf16 here; measured 12-17, keeping them fp32
// is as close or closer to float32 at the position the loop reads, for 0.1 s on a 3,149-token prompt), zeros beyond.
__global__ void k_soft_seq(float* sc, int T, int G, int n, int Lmax, float scale) {
    __shared__ float sh[256];
    const int rr = blockIdx.x, tid = threadIdx.x, t = (rr / G) % T, L = n + t + 1;
    float* s = sc + (size_t)rr * Lmax;
    float m = -INFINITY;
    for (int j = tid; j < L; j += 256) m = fmaxf(m, s[j] * scale);
    sh[tid] = m; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] = fmaxf(sh[tid], sh[tid + o]); __syncthreads(); }
    m = sh[0]; __syncthreads();
    float tot = 0.f;
    for (int j = tid; j < L; j += 256) tot += expf(s[j] * scale - m);
    sh[tid] = tot; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float inv = 1.f / sh[0];
    for (int j = tid; j < Lmax; j += 256) s[j] = j < L ? expf(s[j] * scale - m) * inv : 0.f;
}
// The values of the keys 0 .. Lmax - 1 of every KV head, widened to fp32 (exact): vf [Hkv][Lmax][D] from the slab [Hkv][cap][D].
__global__ void k_widen(const bf16* __restrict__ vS, float* __restrict__ vf, int Hkv, int cap, int Lmax, int D) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)Hkv * Lmax * D) return;
    const int hk = (int)(idx / ((size_t)Lmax * D)); const size_t rest = idx % ((size_t)Lmax * D);
    vf[idx] = b2f(vS[(size_t)hk * cap * D + rest]);
}
// The GEMM's output [kv head][token * G + g][D] (fp32) back to the hidden layout [token][head * D + d], rounded to bf16.
__global__ void k_att_pack(const float* __restrict__ fo2, bf16* __restrict__ att, int T, int H, int D, int G) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int t = idx / H, e = idx % H, d = e % D, hq = e / D, hk = hq / G, g = hq % G;
    att[idx] = f2b(fo2[(((size_t)hk * T + t) * G + g) * D + d]);
}

// ---- N2 kernels: the diffusion head (VibeVoiceDiffusionHead) ----
// c = round(cond_proj + temb); sc = silu(c): the input of every adaLN linear of this diffusion step.
__global__ void k_c_silu(const float* __restrict__ fcp, const bf16* __restrict__ temb, bf16* __restrict__ sc, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float c = rnd(rnd(fcp[i]) + b2f(temb[i]));
    sc[i] = f2b(c / (1.f + expf(-c)));
}
// x[r] = round(noisy_images_proj(speech)[r mod N]): the same latent on the conditioned and unconditioned rows.
__global__ void k_x0(const float* __restrict__ fx, bf16* __restrict__ x, int N, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * N * H) return;
    x[i] = f2b(fx[(size_t)((i / H) % N) * H + i % H]);
}
// modulate(norm(x), shift, scale) = nx * (1 + scale) + shift; mod holds C chunks of H per row: shift, scale(, gate).
__global__ void k_modulate(const bf16* __restrict__ nx, const float* __restrict__ mod, bf16* __restrict__ m, int R, int H, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * H) return;
    const int r = i / H, e = i % H;
    const float* q = mod + (size_t)r * C * H;
    m[i] = f2b(rnd(b2f(nx[i]) * rnd(1.f + rnd(q[H + e]))) + rnd(q[e]));
}
// x = x + gate * ffn(...): gate is the third chunk of the layer's adaLN output.
__global__ void k_gate_resid(bf16* __restrict__ x, const float* __restrict__ mod, const float* __restrict__ fo, int R, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * H) return;
    const int r = i / H, e = i % H;
    x[i] = f2b(b2f(x[i]) + rnd(rnd(mod[(size_t)r * 3 * H + 2 * H + e]) * rnd(fo[i])));
}
// Guidance and the solver step: g = u + cfg * (c - u); prev = a x + b g + c m_prev; m = d x + e g (the solver's stored output).
__global__ void k_cfg_step(const float* __restrict__ eps, bf16* __restrict__ sp, float* __restrict__ mprev, int N, int Dl, float cfg,
                           float ca, float cb, float cc, float cd, float ce, int has_prev) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * Dl) return;
    const float c = rnd(eps[i]), u = rnd(eps[(size_t)N * Dl + i]);
    const float g = rnd(u + rnd(cfg * rnd(c - u)));
    const float x = b2f(sp[i]);
    const float prev = ca * x + cb * g + (has_prev ? cc * mprev[i] : 0.f);
    mprev[i] = rnd(cd * x + ce * g);
    sp[i] = f2b(prev);
}

// ---- N3 kernels: the tokenizers' streaming conv networks. Activations are [T, C] bf16 (one row per time step); a
// layer's streaming state is [C, len] bf16 as VibeVoiceTokenizerStreamingCache holds it (channel-major). ----
// The value at position p of cat(state, src) for channel c; a null state of length len_in reads as zeros.
static inline __device__ float cat_at(const bf16* st, int len_in, const bf16* src, int C, int c, int p) {
    if (p < len_in) return st ? b2f(st[(size_t)c * len_in + p]) : 0.f;
    return b2f(src[(size_t)(p - len_in) * C + c]);
}
// New state = the last len_out positions of cat(state, src).
__global__ void k_state(const bf16* __restrict__ st, int len_in, const bf16* __restrict__ src, bf16* __restrict__ out, int len_out, int T, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * len_out) return;
    const int c = i / len_out, q = i % len_out;
    out[i] = f2b(cat_at(st, len_in, src, C, c, len_in + T - len_out + q));
}
// Depthwise causal conv of the normed input (with its state as left context), times gamma, added to x.
__global__ void k_dw_block(bf16* __restrict__ x, const bf16* __restrict__ nx, const bf16* __restrict__ w, const bf16* __restrict__ b, const bf16* __restrict__ gamma,
                           const bf16* __restrict__ st, int T, int C, int k, int ctx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int t = i / C, c = i % C;
    float acc = 0.f;
    for (int j = 0; j < k; ++j) acc = fmaf(b2f(w[(size_t)c * k + j]), cat_at(st, ctx, nx, C, c, t + j), acc);
    if (b) acc = rnd(acc) + b2f(b[c]);   // torch: the conv result is rounded to bf16, then the bias is added (output.add_(bias))
    x[i] = f2b(b2f(x[i]) + rnd(b2f(gamma[c]) * rnd(acc)));
}
// Patches of a dense causal conv: patch[to, c*k + j] = cat(state, x)[c, to*s + j].
// Positions past the input's end read as zeros (the non-streaming path's right padding on a clip's last, partial stride).
__global__ void k_patch(const bf16* __restrict__ st, const bf16* __restrict__ x, bf16* __restrict__ patch, int To, int Cin, int k, int s, int ctx, int Tin) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K = Cin * k;
    if (i >= (size_t)To * K) return;
    const int to = (int)(i / K), e = (int)(i % K), c = e / k, j = e % k, p = to * s + j;
    patch[i] = p >= ctx + Tin ? f2b(0.f) : f2b(cat_at(st, ctx, x, Cin, c, p));
}
// out = round(f + b): a linear on a contiguous input (addmm), one rounding.
__global__ void k_bias_once(const float* __restrict__ f, const bf16* __restrict__ b, bf16* __restrict__ out, int total, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = f2b(f[i] + (b ? b2f(b[i % N]) : 0.f));
}
__global__ void k_bias_round(const float* __restrict__ f, const bf16* __restrict__ b, bf16* __restrict__ out, int total, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = b ? f2b(rnd(f[i]) + b2f(b[i % N])) : f2b(f[i]);   // conv, then bias: two roundings, as torch
}
// act = gelu(round(f + b)), exact (erf) GELU.
__global__ void k_bias_gelu(const float* __restrict__ f, const bf16* __restrict__ b, bf16* __restrict__ act, int total, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = b ? rnd(rnd(f[i]) + b2f(b[i % N])) : rnd(f[i]);   // linear on a permuted (non-contiguous) input: matmul, then + bias
    act[i] = f2b(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
}
// x = x + round(gamma * round(f + b)).
__global__ void k_ffn_resid(bf16* __restrict__ x, const float* __restrict__ f, const bf16* __restrict__ b, const bf16* __restrict__ g, int total, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = i % C;
    const float v = b ? rnd(rnd(f[i]) + b2f(b[c])) : rnd(f[i]);
    x[i] = f2b(b2f(x[i]) + rnd(b2f(g[c]) * v));
}
// Rows for a transposed conv: the last frame of the state first (when there is one), then the new frames.
__global__ void k_tr_rows(const bf16* __restrict__ st, int len_in, const bf16* __restrict__ x, bf16* __restrict__ rows, int T, int C, int hp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (T + hp) * C) return;
    const int r = i / C, c = i % C;
    rows[i] = (hp && r == 0) ? st[(size_t)c * len_in + len_in - 1] : x[(size_t)(r - hp) * C + c];
}
// Overlap-add of a stride-s, kernel-2s transposed conv, right half of the last frame held back (causal trim):
// out[t*s + r, o] = b[o] + full[t][o, r] + full[t-1][o, s + r].
__global__ void k_ola(const float* __restrict__ full, const bf16* __restrict__ b, bf16* __restrict__ out, int T, int Cout, int k, int s, int hp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * s * Cout) return;
    const int n = i / Cout, o = i % Cout, t = n / s, r = n % s, row = t + hp;
    const size_t W = (size_t)Cout * k;
    float acc = full[row * W + (size_t)o * k + r];
    if (row > 0) acc += full[(row - 1) * W + (size_t)o * k + s + r];
    out[i] = b ? f2b(rnd(acc) + b2f(b[o])) : f2b(acc);
}

// ---- T5 kernels: torch's CUDA random streams, reproduced (aten/src/ATen/native/cuda/DistributionTemplates.h). A call for numel
// values runs gridDim.x blocks of 256 threads; thread i owns the Philox4x32-10 stream (seed, subsequence i, offset) and writes
// value j of its k-th four-tuple to element i + 256 * gridDim.x * (4 k + j). kind 0: standard normal; 1: uniform on [0, 1). ----
__global__ void k_torch_rand(float* __restrict__ out, int numel, unsigned long long seed, unsigned long long offset, int kind) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, idx, offset, &state);
    const int rounded = ((numel - 1) / (stride * 4) + 1) * stride * 4;
    for (int li = idx; li < rounded; li += stride * 4) {
        const float4 r = kind == 0 ? curand_normal4(&state) : curand_uniform4(&state);
        const float v[4] = {r.x, r.y, r.z, r.w};
        for (int ii = 0; ii < 4; ++ii) {
            const int l = li + stride * ii;
            // normal: torch stores value * std + mean (std 1, mean 0), which turns an exact -0.0 into +0.0
            if (l < numel) out[l] = kind == 0 ? v[ii] * 1.0f + 0.0f : (v[ii] == 1.0f ? 0.0f : v[ii]);
        }
    }
}

// The sinusoid of TimestepEmbedder.timestep_embedding for one timestep value t (already rounded to bf16, as t.to(bf16) is):
// out[i] = cos(t f_i) for i < half, sin(t f_(i - half)) after; f_j = exp(-ln(10000) j / half), all in fp32, stored bf16.
__global__ void k_tfreq(bf16* __restrict__ out, float t, int half) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * half) return;
    const int j = i % half;
    const float a = t * expf((-9.210340371976184f * (float)j) / (float)half);
    out[i] = f2b(i < half ? cosf(a) : sinf(a));
}
__global__ void k_round_silu(const float* __restrict__ f, bf16* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = rnd(f[i]);
    out[i] = f2b(v / (1.f + expf(-v)));
}
// The RoPE tables of Qwen2RotaryEmbedding for positions 0 .. n - 1: emb = pos * inv_freq (fp32), cos and sin stored bf16,
// the half-table repeated (cat(freqs, freqs)).
__global__ void k_rope(bf16* __restrict__ cosT, bf16* __restrict__ sinT, const float* __restrict__ inv, int n, int D) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * D) return;
    const int pos = (int)(i / D), d = (int)(i % D);
    const float a = (float)pos * inv[d % (D / 2)];
    cosT[i] = f2b(cosf(a)); sinT[i] = f2b(sinf(a));
}

struct Layer { const bf16 *ln1, *wq, *bq, *wk, *bk, *wv, *bv, *wo, *ln2, *wg, *wu, *wd; };
struct LM {
    int L = 0, H = 0, Hq = 0, Hkv = 0, D = 0, I = 0, KV = 0, maxR = 0, tab = 0;
    float eps = 1e-6f, scale = 1.f;
    std::vector<Layer> layers;
    const bf16 *normw = nullptr, *cosT = nullptr, *sinT = nullptr;
    bf16 *h = nullptr, *x = nullptr, *act = nullptr, *att = nullptr;
    float *fq = nullptr, *fk = nullptr, *fv = nullptr, *fo = nullptr, *fg = nullptr, *fu = nullptr, *qf = nullptr, *sc = nullptr, *part = nullptr, *fo2 = nullptr;
    bf16* qb = nullptr; float* vf = nullptr;
    size_t sc_cap = 0, part_cap = 0, vf_cap = 0;
};
static LM g_lm;

static cublasStatus_t gemm_f32(const bf16* x, const bf16* W, float* y, int T, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;   // column-major view: Y[N, T] = W[K, N]^T @ X[K, T]
    return cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha, W, CUDA_R_16BF, K, x, CUDA_R_16BF, K,
                        &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
#define GRID(n) (unsigned)(((size_t)(n) + 255) / 256), 256
#define BL(call) do { cublasStatus_t st_ = (call); if (st_ != CUBLAS_STATUS_SUCCESS) return 2000 + (int)st_; } while (0)
#define CU(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return 1000 + (int)e_; } while (0)

enum { OP_CONV = 0, OP_CONVTR = 1, OP_BLOCK = 2 };
struct COp { int kind, Cin, Cout, k, s, ctx; const bf16 *w, *b, *n1, *gamma, *n2, *w1, *b1, *w2, *b2, *g2; };
struct CNet {
    std::vector<COp> ops; int T0 = 0, C0 = 0, outTC = 0; float eps = 1e-5f; bool ready = false;
    bf16 *xa = nullptr, *xb = nullptr, *nx = nullptr, *act = nullptr, *patch = nullptr; float* f = nullptr;
};
static std::vector<CNet> g_nets;

// y[T, N] (fp32) = x[T, K] @ Wm[K, N] with Wm row-major (the layout of a ConvTranspose1d weight [Cin, Cout*k]).
static cublasStatus_t gemm_f32_n(const bf16* x, const bf16* Wm, float* y, int T, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;   // column-major view: Y[N, T] = A[N, K] @ X[K, T]
    return cublasGemmEx(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, N, T, K, &alpha, Wm, CUDA_R_16BF, N, x, CUDA_R_16BF, K,
                        &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

struct DLayer { const bf16 *ada, *normw, *wg, *wu, *wd; };
struct Diff {
    int H = 0, I = 0, Dl = 0, nl = 0, maxN = 0; float eps = 1e-5f;
    std::vector<DLayer> layers;
    const bf16 *wnoisy = nullptr, *wcond = nullptr, *wfada = nullptr, *wflin = nullptr;
    bf16 *x = nullptr, *nx = nullptr, *m = nullptr, *sc = nullptr, *act = nullptr, *sp = nullptr;
    float *fcp = nullptr, *fmod = nullptr, *fg = nullptr, *fu = nullptr, *fo = nullptr, *fx = nullptr, *feps = nullptr, *mprev = nullptr;
};
static Diff g_df;

extern "C" {

// 0 on success; otherwise the cuBLAS status. Call once, after torch has made its CUDA context current on this thread.
int vvn_init() {
    if (g_blas) return 0;
    cublasStatus_t st = cublasCreate(&g_blas);
    if (st != CUBLAS_STATUS_SUCCESS) { g_blas = nullptr; return (int)st; }
    return 0;
}

// y[T, N] = x[T, K] @ W[N, K]^T (+ bias[N]); all bf16, row-major (torch layout), fp32 accumulation. bias may be null.
int vvn_linear_bf16(const bf16* x, const bf16* W, const bf16* bias, bf16* y, int T, int N, int K) {
    if (!g_blas) return -1;
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha, W, CUDA_R_16BF, K, x, CUDA_R_16BF, K,
                                     &beta, y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    if (bias) {
        int total = T * N;
        vvn_add_bias_bf16<<<GRID(total)>>>(y, bias, total, N);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return 1000 + (int)e;
    }
    return 0;
}

// The language model: sizes and scratch. max_rows = positive + negative rows of one call.
int vvn_lm_create(int n_layers, int hidden, int n_heads, int n_kv_heads, int inter, float eps, int max_rows) {
    if (!g_blas) return -1;
    LM& m = g_lm;
    if (m.L) return -2;   // one model per process
    if (hidden % n_heads || n_heads % n_kv_heads || (hidden / n_heads) % 2) return -3;
    m.L = n_layers; m.H = hidden; m.Hq = n_heads; m.Hkv = n_kv_heads; m.D = hidden / n_heads; m.I = inter; m.KV = n_kv_heads * m.D;
    m.eps = eps; m.scale = 1.f / sqrtf((float)m.D); m.maxR = max_rows; m.layers.resize(n_layers);
    const size_t R = max_rows;
    CU(cudaMalloc(&m.h, R * hidden * sizeof(bf16))); CU(cudaMalloc(&m.x, R * hidden * sizeof(bf16)));
    CU(cudaMalloc(&m.att, R * hidden * sizeof(bf16))); CU(cudaMalloc(&m.act, R * inter * sizeof(bf16)));
    CU(cudaMalloc(&m.fq, R * hidden * sizeof(float))); CU(cudaMalloc(&m.qf, R * hidden * sizeof(float))); CU(cudaMalloc(&m.fo, R * hidden * sizeof(float)));
    CU(cudaMalloc(&m.fk, R * m.KV * sizeof(float))); CU(cudaMalloc(&m.fv, R * m.KV * sizeof(float)));
    CU(cudaMalloc(&m.fg, R * inter * sizeof(float))); CU(cudaMalloc(&m.fu, R * inter * sizeof(float)));
    CU(cudaMalloc(&m.qb, R * hidden * sizeof(bf16))); CU(cudaMalloc(&m.fo2, R * hidden * sizeof(float)));
    return 0;
}

int vvn_lm_set_layer(int i, const bf16* ln1, const bf16* wq, const bf16* bq, const bf16* wk, const bf16* bk, const bf16* wv, const bf16* bv,
                     const bf16* wo, const bf16* ln2, const bf16* wg, const bf16* wu, const bf16* wd) {
    if (i < 0 || i >= g_lm.L) return -3;
    g_lm.layers[i] = Layer{ln1, wq, bq, wk, bk, wv, bv, wo, ln2, wg, wu, wd};
    return 0;
}

// The final norm's weight and the RoPE tables cos/sin[tab_len, D] (bf16, as lm.rotary_emb returns them for positions 0..tab_len-1).
int vvn_lm_set_final(const bf16* normw, const bf16* cosT, const bf16* sinT, int tab_len) {
    g_lm.normw = normw; g_lm.cosT = cosT; g_lm.sinT = sinT; g_lm.tab = tab_len;
    return 0;
}

// One decode step. embP, embN: [B, H] bf16, the new token's input embedding per row and side. out: [2B, H] bf16 (positive rows
// first), the final-norm hidden states. kptr, vptr: 2 * L device pointers, layer i's positive slab at [2i], negative at [2i+1],
// each [B, Hkv, cap, D] bf16. cap, n, pos: per side (0 positive, 1 negative): slab capacity, keys already in the slab, and
// the new token's position. kstart: per side, the first visible key (0 = all; the generate loop masks the negative side's
// earlier keys when a speech segment starts). The step writes the new key/value at index n; the caller then counts it.
int vvn_lm_step(const bf16* embP, const bf16* embN, bf16* out, int B, void* const* kptr, void* const* vptr,
                const int* cap, const int* n, const int* pos, const int* kstart) {
    LM& m = g_lm;
    if (!m.L || !m.normw) return -1;
    const int R = 2 * B, H = m.H, D = m.D, KV = m.KV, I = m.I;
    if (B < 1 || R > m.maxR || n[0] >= cap[0] || n[1] >= cap[1] || pos[0] >= m.tab || pos[1] >= m.tab || pos[0] < 0 || pos[1] < 0) return -4;
    if (kstart[0] < 0 || kstart[1] < 0 || kstart[0] > n[0] || kstart[1] > n[1]) return -4;
    const int LP = n[0] + 1, LN = n[1] + 1, Lmax = LP > LN ? LP : LN;
    const size_t need = (size_t)R * m.Hq * Lmax;
    if (need > m.sc_cap) {
        if (m.sc) CU(cudaFree(m.sc));
        m.sc = nullptr; m.sc_cap = 0;
        const size_t want = need * 2;
        CU(cudaMalloc(&m.sc, want * sizeof(float))); m.sc_cap = want;
    }
    const int nC = (Lmax + ACH - 1) / ACH;
    const size_t need_part = (size_t)R * m.Hq * nC * D;
    if (need_part > m.part_cap) {
        if (m.part) CU(cudaFree(m.part));
        m.part = nullptr; m.part_cap = 0;
        CU(cudaMalloc(&m.part, need_part * 2 * sizeof(float))); m.part_cap = need_part * 2;
    }
    CU(cudaMemcpyAsync(m.h, embP, (size_t)B * H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    CU(cudaMemcpyAsync(m.h + (size_t)B * H, embN, (size_t)B * H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    const bf16 *cP = m.cosT + (size_t)pos[0] * D, *sP = m.sinT + (size_t)pos[0] * D, *cN = m.cosT + (size_t)pos[1] * D, *sN = m.sinT + (size_t)pos[1] * D;
    for (int i = 0; i < m.L; ++i) {
        const Layer& l = m.layers[i];
        bf16 *kP = (bf16*)kptr[2 * i], *kN = (bf16*)kptr[2 * i + 1], *vP = (bf16*)vptr[2 * i], *vN = (bf16*)vptr[2 * i + 1];
        k_rmsnorm<<<R, 256>>>(m.h, l.ln1, m.x, H, m.eps);
        BL(gemm_f32(m.x, l.wq, m.fq, R, H, H)); BL(gemm_f32(m.x, l.wk, m.fk, R, KV, H)); BL(gemm_f32(m.x, l.wv, m.fv, R, KV, H));
        k_qkv_post<<<GRID((size_t)R * H)>>>(m.fq, m.fk, m.fv, l.bq, l.bk, l.bv, cP, sP, cN, sN, kP, vP, kN, vN, m.qf, B, H, KV, D, m.Hkv, cap[0], cap[1], n[0], n[1]);
        k_attn_scores<<<GRID(need)>>>(m.qf, kP, kN, m.sc, B, H, D, m.Hq, m.Hkv, cap[0], cap[1], LP, LN, Lmax, m.scale, kstart[0], kstart[1]);
        k_attn_softmax<<<R * m.Hq, 256>>>(m.sc, B, m.Hq, LP, LN, Lmax, kstart[0], kstart[1]);
        k_attn_part<<<GRID((size_t)R * m.Hq * nC * D)>>>(m.sc, vP, vN, m.part, B, D, m.Hq, m.Hkv, cap[0], cap[1], LP, LN, Lmax, kstart[0], kstart[1], nC);
        k_attn_fin<<<GRID((size_t)R * H)>>>(m.part, m.att, R * m.Hq, nC, D);
        BL(gemm_f32(m.att, l.wo, m.fo, R, H, H));
        k_resid<<<GRID((size_t)R * H)>>>(m.h, m.fo, R * H);
        k_rmsnorm<<<R, 256>>>(m.h, l.ln2, m.x, H, m.eps);
        BL(gemm_f32(m.x, l.wg, m.fg, R, I, H)); BL(gemm_f32(m.x, l.wu, m.fu, R, I, H));
        k_silu_mul<<<GRID((size_t)R * I)>>>(m.fg, m.fu, m.act, R * I);
        BL(gemm_f32(m.act, l.wd, m.fo, R, H, I));
        k_resid<<<GRID((size_t)R * H)>>>(m.h, m.fo, R * H);
    }
    k_rmsnorm<<<R, 256>>>(m.h, m.normw, out, H, m.eps);
    CU(cudaGetLastError());
    return 0;
}

// T new tokens of one side in one call, causal among themselves, after n keys already in that side's slabs (all visible):
// the prompt's prefill, in chunks of at most max_rows tokens, and the negative side's first token. emb [T, H] bf16; out [T, H]:
// the final-norm hidden states. kptr, vptr: L slabs, each [1, Hkv, cap, D]. The tokens take positions pos0 .. pos0 + T - 1
// and slab indices n .. n + T - 1; the caller counts them.
int vvn_lm_tokens(const bf16* emb, bf16* out, int T, void* const* kptr, void* const* vptr, int cap, int n, int pos0) {
    LM& m = g_lm;
    if (!m.L || !m.normw) return -1;
    const int H = m.H, D = m.D, KV = m.KV, I = m.I;
    if (T < 1 || T > m.maxR || n < 0 || n + T > cap || pos0 < 0 || pos0 + T > m.tab) return -4;
    const int Lmax = n + T, G = m.Hq / m.Hkv;
    const size_t need = (size_t)T * m.Hq * Lmax;
    if (need > m.sc_cap) {
        if (m.sc) CU(cudaFree(m.sc));
        m.sc = nullptr; m.sc_cap = 0;
        CU(cudaMalloc(&m.sc, need * sizeof(float))); m.sc_cap = need;
    }
    const size_t need_vf = (size_t)m.Hkv * Lmax * D;
    if (need_vf > m.vf_cap) {
        if (m.vf) CU(cudaFree(m.vf));
        m.vf = nullptr; m.vf_cap = 0;
        CU(cudaMalloc(&m.vf, need_vf * 2 * sizeof(float))); m.vf_cap = need_vf * 2;
    }
    CU(cudaMemcpyAsync(m.h, emb, (size_t)T * H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    for (int i = 0; i < m.L; ++i) {
        const Layer& l = m.layers[i];
        bf16 *kS = (bf16*)kptr[i], *vS = (bf16*)vptr[i];
        k_rmsnorm<<<T, 256>>>(m.h, l.ln1, m.x, H, m.eps);
        BL(gemm_f32(m.x, l.wq, m.fq, T, H, H)); BL(gemm_f32(m.x, l.wk, m.fk, T, KV, H)); BL(gemm_f32(m.x, l.wv, m.fv, T, KV, H));
        k_qkv_seq<<<GRID((size_t)T * H)>>>(m.fq, m.fk, m.fv, l.bq, l.bk, l.bv, m.cosT, m.sinT, kS, vS, m.qb, T, H, KV, D, m.Hkv, G, cap, n, pos0);
        // attention by two GEMMs per KV head: scores = queries x keys^T (bf16 in, fp32 out, on the tensor cores), softmax with
        // each row's causal limit, then probabilities x values in fp32 (the values widened exactly)
        for (int hk = 0; hk < m.Hkv; ++hk) {
            const size_t ro = (size_t)hk * T * G;
            BL(gemm_f32(m.qb + ro * D, kS + (size_t)hk * cap * D, m.sc + ro * Lmax, T * G, Lmax, D));
        }
        k_soft_seq<<<T * m.Hq, 256>>>(m.sc, T, G, n, Lmax, m.scale);
        k_widen<<<GRID(need_vf)>>>(vS, m.vf, m.Hkv, cap, Lmax, D);
        for (int hk = 0; hk < m.Hkv; ++hk) {   // out [T*G][D] = P [T*G][Lmax] x V [Lmax][D]; column-major view: Y[D, T*G] = V^T[D, Lmax] x P^T[Lmax, T*G]
            const size_t ro = (size_t)hk * T * G; const float one = 1.0f, zero = 0.0f;
            BL(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, D, T * G, Lmax, &one, m.vf + (size_t)hk * Lmax * D, D, m.sc + ro * Lmax, Lmax, &zero, m.fo2 + ro * D, D));
        }
        k_att_pack<<<GRID((size_t)T * H)>>>(m.fo2, m.att, T, H, D, G);
        BL(gemm_f32(m.att, l.wo, m.fo, T, H, H));
        k_resid<<<GRID((size_t)T * H)>>>(m.h, m.fo, T * H);
        k_rmsnorm<<<T, 256>>>(m.h, l.ln2, m.x, H, m.eps);
        BL(gemm_f32(m.x, l.wg, m.fg, T, I, H)); BL(gemm_f32(m.x, l.wu, m.fu, T, I, H));
        k_silu_mul<<<GRID((size_t)T * I)>>>(m.fg, m.fu, m.act, T * I);
        BL(gemm_f32(m.act, l.wd, m.fo, T, H, I));
        k_resid<<<GRID((size_t)T * H)>>>(m.h, m.fo, T * H);
    }
    k_rmsnorm<<<T, 256>>>(m.h, m.normw, out, H, m.eps);
    CU(cudaGetLastError());
    return 0;
}

// numel values from the stream of a torch CUDA generator with this seed, at this offset (0 after manual_seed): out [numel] fp32.
// kind 0 = torch.randn, 1 = torch.rand (both for dtype float32). next_offset receives the generator's offset after the call.
int vvn_torch_rand(float* out, int numel, unsigned long long seed, unsigned long long offset, int kind, unsigned long long* next_offset) {
    if (numel < 1) return -4;
    static int max_blocks = 0;
    if (!max_blocks) {
        int dev = 0; cudaDeviceProp pr;
        CU(cudaGetDevice(&dev)); CU(cudaGetDeviceProperties(&pr, dev));
        max_blocks = pr.multiProcessorCount * (pr.maxThreadsPerMultiProcessor / 256);
    }
    const unsigned grid = (unsigned)std::min<long long>(max_blocks, ((long long)numel + 255) / 256);
    k_torch_rand<<<grid, 256>>>(out, numel, seed, offset, kind);
    CU(cudaGetLastError());
    if (next_offset) *next_offset = offset + (unsigned long long)(((long long)numel - 1) / (256LL * grid * 4) + 1) * 4;
    return 0;
}

// Host arithmetic of the loop (native/turboc/vv_loop.hpp), exported for the tests.
int vvn_sample_token(const float* logits, int n, int do_sample, float temperature, double top_p, float u) {
    return vv::sample_token(logits, n, do_sample != 0, temperature, top_p, u);
}
int vvn_sample_tokens(const float* logits, int rows, int n, int do_sample, float temperature, double top_p, const float* u, int* out) {
    for (int r = 0; r < rows; ++r) out[r] = vv::sample_token(logits + (size_t)r * n, n, do_sample != 0, temperature, top_p, u[r]);
    return 0;
}
int vvn_solver_tables(int steps, int train, long long* timesteps, float* sigmas, float* coef) {
    if (steps < 1 || train < 2) return -4;
    const vv::Solver s = vv::solver_tables(steps, train);
    for (int k = 0; k < steps; ++k) timesteps[k] = s.timesteps[k];
    for (int k = 0; k <= steps; ++k) sigmas[k] = s.sigmas[k];
    for (int k = 0; k < steps * 5; ++k) coef[k] = s.coef[k];
    return 0;
}
// The head's timestep embedding t_embedder(t) for one timestep, written to `rows` rows of out [rows, H] bf16.
// w1 [H, F] and w2 [H, H]: the embedder's two linears (no bias). F: the frequency embedding size (256).
int vvn_temb(long long t, const bf16* w1, const bf16* w2, bf16* out, int H, int F, int rows) {
    if (!g_blas) return -1;
    static bf16 *fr = nullptr, *a = nullptr; static float* f = nullptr; static int cap = 0;
    if (H > cap || !fr) {
        if (fr) { CU(cudaFree(fr)); CU(cudaFree(a)); CU(cudaFree(f)); }
        CU(cudaMalloc(&fr, 4096 * sizeof(bf16))); CU(cudaMalloc(&a, (size_t)H * sizeof(bf16))); CU(cudaMalloc(&f, (size_t)H * sizeof(float))); cap = H;
    }
    if (F > 4096 || F % 2 || rows < 1) return -4;
    const float tb = __bfloat162float(__float2bfloat16((float)t));   // t.repeat(rows).to(bf16)
    k_tfreq<<<GRID(F)>>>(fr, tb, F / 2);
    BL(gemm_f32(fr, w1, f, 1, H, F));
    k_round_silu<<<GRID(H)>>>(f, a, H);
    BL(gemm_f32(a, w2, f, 1, H, H));
    k_bias_once<<<GRID(H)>>>(f, nullptr, out, H, H);
    for (int r = 1; r < rows; ++r) CU(cudaMemcpyAsync(out + (size_t)r * H, out, (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    CU(cudaGetLastError());
    return 0;
}
// cos, sin [n, D] bf16 for positions 0 .. n - 1 from inv_freq [D / 2] (host floats).
int vvn_rope_table(bf16* cosT, bf16* sinT, int n, int D, const float* inv_freq) {
    float* inv = nullptr;
    CU(cudaMalloc(&inv, (size_t)(D / 2) * sizeof(float)));
    CU(cudaMemcpy(inv, inv_freq, (size_t)(D / 2) * sizeof(float), cudaMemcpyHostToDevice));
    k_rope<<<GRID((size_t)n * D)>>>(cosT, sinT, inv, n, D);
    CU(cudaDeviceSynchronize()); CU(cudaFree(inv));
    return 0;
}

// The diffusion head: sizes and scratch. max_n = frames (rows that diffuse) per call; the head runs on 2 * max_n rows.
int vvn_diff_create(int hidden, int inter, int latent, int n_layers, float eps, int max_n) {
    if (!g_blas) return -1;
    Diff& d = g_df;
    if (d.H) return -2;
    d.H = hidden; d.I = inter; d.Dl = latent; d.nl = n_layers; d.eps = eps; d.maxN = max_n; d.layers.resize(n_layers);
    const size_t R = 2 * (size_t)max_n, N = max_n;
    CU(cudaMalloc(&d.x, R * hidden * sizeof(bf16))); CU(cudaMalloc(&d.nx, R * hidden * sizeof(bf16))); CU(cudaMalloc(&d.m, R * hidden * sizeof(bf16)));
    CU(cudaMalloc(&d.sc, R * hidden * sizeof(bf16))); CU(cudaMalloc(&d.act, R * inter * sizeof(bf16))); CU(cudaMalloc(&d.sp, N * latent * sizeof(bf16)));
    CU(cudaMalloc(&d.fcp, R * hidden * sizeof(float))); CU(cudaMalloc(&d.fmod, R * 3 * hidden * sizeof(float))); CU(cudaMalloc(&d.fo, R * hidden * sizeof(float)));
    CU(cudaMalloc(&d.fg, R * inter * sizeof(float))); CU(cudaMalloc(&d.fu, R * inter * sizeof(float)));
    CU(cudaMalloc(&d.fx, N * hidden * sizeof(float))); CU(cudaMalloc(&d.feps, R * latent * sizeof(float))); CU(cudaMalloc(&d.mprev, N * latent * sizeof(float)));
    return 0;
}

int vvn_diff_set_layer(int i, const bf16* ada, const bf16* normw, const bf16* wg, const bf16* wu, const bf16* wd) {
    if (i < 0 || i >= g_df.nl) return -3;
    g_df.layers[i] = DLayer{ada, normw, wg, wu, wd};
    return 0;
}

int vvn_diff_set_final(const bf16* wnoisy, const bf16* wcond, const bf16* wfada, const bf16* wflin) {
    g_df.wnoisy = wnoisy; g_df.wcond = wcond; g_df.wfada = wfada; g_df.wflin = wflin;
    return 0;
}

// One frame's sampling loop. cond: [2N, H] bf16 (conditioned rows, then unconditioned). noise: [N, latent] bf16. out: [N, latent]
// bf16. temb: `steps` device pointers, each [2N, H] bf16 (the timestep embedding of that step, per row). coef: steps * 5 floats
// (a, b, c, d, e of k_cfg_step, from the solver). cfg: the guidance scale.
int vvn_diff_run(const bf16* cond, const bf16* noise, bf16* out, int N, int steps, void* const* temb, const float* coef, float cfg) {
    Diff& d = g_df;
    if (!d.H || !d.wnoisy) return -1;
    if (N < 1 || N > d.maxN) return -4;
    const int R = 2 * N, H = d.H, I = d.I, Dl = d.Dl;
    BL(gemm_f32(cond, d.wcond, d.fcp, R, H, H));
    CU(cudaMemcpyAsync(d.sp, noise, (size_t)N * Dl * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    for (int k = 0; k < steps; ++k) {
        BL(gemm_f32(d.sp, d.wnoisy, d.fx, N, H, Dl));
        k_x0<<<GRID((size_t)R * H)>>>(d.fx, d.x, N, H);
        k_c_silu<<<GRID((size_t)R * H)>>>(d.fcp, (const bf16*)temb[k], d.sc, R * H);
        for (int i = 0; i < d.nl; ++i) {
            const DLayer& l = d.layers[i];
            BL(gemm_f32(d.sc, l.ada, d.fmod, R, 3 * H, H));
            k_rmsnorm<<<R, 256>>>(d.x, l.normw, d.nx, H, d.eps);
            k_modulate<<<GRID((size_t)R * H)>>>(d.nx, d.fmod, d.m, R, H, 3);
            BL(gemm_f32(d.m, l.wg, d.fg, R, I, H)); BL(gemm_f32(d.m, l.wu, d.fu, R, I, H));
            k_silu_mul<<<GRID((size_t)R * I)>>>(d.fg, d.fu, d.act, R * I);
            BL(gemm_f32(d.act, l.wd, d.fo, R, H, I));
            k_gate_resid<<<GRID((size_t)R * H)>>>(d.x, d.fmod, d.fo, R, H);
        }
        BL(gemm_f32(d.sc, d.wfada, d.fmod, R, 2 * H, H));
        k_rmsnorm<<<R, 256>>>(d.x, nullptr, d.nx, H, d.eps);
        k_modulate<<<GRID((size_t)R * H)>>>(d.nx, d.fmod, d.m, R, H, 2);
        BL(gemm_f32(d.m, d.wflin, d.feps, R, Dl, H));
        const float* c = coef + 5 * k;
        k_cfg_step<<<GRID((size_t)N * Dl)>>>(d.feps, d.sp, d.mprev, N, Dl, cfg, c[0], c[1], c[2], c[3], c[4], k > 0);
    }
    CU(cudaMemcpyAsync(out, d.sp, (size_t)N * Dl * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    CU(cudaGetLastError());
    return 0;
}

// ---- N3: a streaming conv network, described layer by layer, then run one frame at a time ----
// A new network whose input is [T0, C0]; returns its id (>= 0).
int vvn_net_create(int T0, int C0, float eps) {
    if (!g_blas) return -1;
    g_nets.emplace_back(); CNet& n = g_nets.back(); n.T0 = T0; n.C0 = C0; n.eps = eps;
    return (int)g_nets.size() - 1;
}
// kind 0: dense causal Conv1d, weight [Cout, Cin, k]; kind 1: ConvTranspose1d with k == 2 s, weight [Cin, Cout, k]. bias [Cout] or null.
int vvn_net_add_conv(int id, int kind, int Cin, int Cout, int k, int s, int ctx, const bf16* w, const bf16* b) {
    if (id < 0 || id >= (int)g_nets.size() || g_nets[id].ready) return -3;
    if (kind == OP_CONVTR && k != 2 * s) return -5;
    if (kind == OP_CONV && ctx != k - s) return -5;
    COp o{}; o.kind = kind; o.Cin = Cin; o.Cout = Cout; o.k = k; o.s = s; o.ctx = ctx; o.w = w; o.b = b;
    g_nets[id].ops.push_back(o); return 0;
}
// A block: RMSNorm, depthwise conv (weight [C, 1, k], state ctx = k - 1), gamma, residual; RMSNorm, linear1 [4C, C], GELU, linear2 [C, 4C], gamma, residual.
int vvn_net_add_block(int id, int C, int k, int ctx, int ffn, const bf16* n1, const bf16* dw, const bf16* db, const bf16* gamma,
                      const bf16* n2, const bf16* w1, const bf16* b1, const bf16* w2, const bf16* b2, const bf16* g2) {
    if (id < 0 || id >= (int)g_nets.size() || g_nets[id].ready) return -3;
    if (ctx != k - 1) return -5;
    COp o{}; o.kind = OP_BLOCK; o.Cin = C; o.Cout = ffn; o.k = k; o.s = 1; o.ctx = ctx; o.w = dw; o.b = db; o.n1 = n1; o.gamma = gamma;
    o.n2 = n2; o.w1 = w1; o.b1 = b1; o.w2 = w2; o.b2 = b2; o.g2 = g2;
    g_nets[id].ops.push_back(o); return 0;
}
// Size the scratch. Returns the output's element count (T * C), or a negative error.
int vvn_net_finish(int id) {
    if (id < 0 || id >= (int)g_nets.size()) return -3;
    CNet& n = g_nets[id];
    size_t mx = (size_t)n.T0 * n.C0, mact = 1, mpatch = 1, mf = 1; int T = n.T0, C = n.C0;
    for (const COp& o : n.ops) {
        if (o.Cin != C) return -6;
        if (o.kind == OP_CONV) {
            if ((T + o.ctx - o.k) % o.s) return -7;
            const int To = (T + o.ctx - o.k) / o.s + 1;
            mpatch = std::max(mpatch, (size_t)To * o.Cin * o.k); mf = std::max(mf, (size_t)To * o.Cout); T = To; C = o.Cout;
        } else if (o.kind == OP_CONVTR) {
            mpatch = std::max(mpatch, (size_t)(T + 1) * o.Cin); mf = std::max(mf, (size_t)(T + 1) * o.Cout * o.k); T = T * o.s; C = o.Cout;
        } else {
            mact = std::max(mact, (size_t)T * o.Cout); mf = std::max(mf, (size_t)T * std::max(o.Cin, o.Cout));
        }
        mx = std::max(mx, (size_t)T * C);
    }
    CU(cudaMalloc(&n.xa, mx * sizeof(bf16))); CU(cudaMalloc(&n.xb, mx * sizeof(bf16))); CU(cudaMalloc(&n.nx, mx * sizeof(bf16)));
    CU(cudaMalloc(&n.act, mact * sizeof(bf16))); CU(cudaMalloc(&n.patch, mpatch * sizeof(bf16))); CU(cudaMalloc(&n.f, mf * sizeof(float)));
    n.outTC = T * C; n.ready = true;
    return n.outTC;
}
// One frame. in: [T0, C0] bf16; out: the network's output, bf16. Per conv layer in order (blocks count their depthwise conv):
// st_in[i] its state [C, st_in_len[i]] or null (null with a length = zeros; length 0 = no state yet), st_out[i] where to write
// the new state [C, st_out_len[i]].
// vvn_net_run_T: the same for an input of Tin <= T0 time steps (a chunk of a longer input). fin = 0: Tin must divide through
// every stride (a whole number of frames). fin = 1: the input's last chunk, any length; a stride that runs past the end
// reads zeros, as the non-streaming convolution's right padding does. A null st_out[i] skips writing that state. t_out
// receives the output's number of time steps.
int vvn_net_run_T(int id, const bf16* in, int Tin, int fin, bf16* out, void* const* st_in, const int* st_in_len, void* const* st_out, const int* st_out_len, int* t_out) {
    if (id < 0 || id >= (int)g_nets.size() || !g_nets[id].ready) return -3;
    CNet& n = g_nets[id];
    if (Tin < 1 || Tin > n.T0) return -4;
    bf16 *cur = n.xa, *oth = n.xb; int T = Tin, C = n.C0, sl = 0;
    CU(cudaMemcpyAsync(cur, in, (size_t)T * C * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    for (const COp& o : n.ops) {
        const bf16* si = (const bf16*)st_in[sl]; bf16* so = (bf16*)st_out[sl]; const int li = st_in_len[sl], lo = st_out_len[sl];
        if (o.kind == OP_CONV) {
            if (li != o.ctx || (so && lo != o.ctx)) return -8;
            const int num = T + o.ctx - o.k + o.s;                    // To = ceil(num / s), as get_extra_padding_for_conv1d
            if (num <= 0 || (!fin && num % o.s)) return -7;
            const int To = (num + o.s - 1) / o.s, K = o.Cin * o.k;
            k_patch<<<GRID((size_t)To * K)>>>(si, cur, n.patch, To, o.Cin, o.k, o.s, o.ctx, T);
            BL(gemm_f32(n.patch, o.w, n.f, To, o.Cout, K));
            k_bias_round<<<GRID((size_t)To * o.Cout)>>>(n.f, o.b, oth, To * o.Cout, o.Cout);
            if (so && lo > 0) k_state<<<GRID((size_t)C * lo)>>>(si, li, cur, so, lo, T, C);
            bf16* t_ = cur; cur = oth; oth = t_; T = To; C = o.Cout;
        } else if (o.kind == OP_CONVTR) {
            if (!so || li < 0 || li > o.ctx || lo != (li + T < o.ctx ? li + T : o.ctx)) return -8;
            const int hp = li > 0 ? 1 : 0;
            k_tr_rows<<<GRID((size_t)(T + hp) * C)>>>(si, li, cur, n.patch, T, C, hp);
            BL(gemm_f32_n(n.patch, o.w, n.f, T + hp, o.Cout * o.k, C));
            k_ola<<<GRID((size_t)T * o.s * o.Cout)>>>(n.f, o.b, oth, T, o.Cout, o.k, o.s, hp);
            if (lo > 0) k_state<<<GRID((size_t)C * lo)>>>(si, li, cur, so, lo, T, C);
            bf16* t_ = cur; cur = oth; oth = t_; T = T * o.s; C = o.Cout;
        } else {
            if (li != o.ctx || (so && lo != o.ctx)) return -8;
            const int F = o.Cout;
            k_rmsnorm<<<T, 256>>>(cur, o.n1, n.nx, C, n.eps);
            if (so && lo > 0) k_state<<<GRID((size_t)C * lo)>>>(si, li, n.nx, so, lo, T, C);
            k_dw_block<<<GRID((size_t)T * C)>>>(cur, n.nx, o.w, o.b, o.gamma, si, T, C, o.k, o.ctx);
            k_rmsnorm<<<T, 256>>>(cur, o.n2, n.nx, C, n.eps);
            BL(gemm_f32(n.nx, o.w1, n.f, T, F, C));
            k_bias_gelu<<<GRID((size_t)T * F)>>>(n.f, o.b1, n.act, T * F, F);
            BL(gemm_f32(n.act, o.w2, n.f, T, C, F));
            k_ffn_resid<<<GRID((size_t)T * C)>>>(cur, n.f, o.b2, o.g2, T * C, C);
        }
        ++sl;
    }
    CU(cudaMemcpyAsync(out, cur, (size_t)T * C * sizeof(bf16), cudaMemcpyDeviceToDevice, 0));
    CU(cudaGetLastError());
    if (t_out) *t_out = T;
    return 0;
}
int vvn_net_run(int id, const bf16* in, bf16* out, void* const* st_in, const int* st_in_len, void* const* st_out, const int* st_out_len) {
    if (id < 0 || id >= (int)g_nets.size()) return -3;
    return vvn_net_run_T(id, in, g_nets[id].T0, 0, out, st_in, st_in_len, st_out, st_out_len, nullptr);
}

// A speech connector (fc1 with bias, RMSNorm, fc2 with bias) on T rows: x [T, Cin] -> out [T, H], bf16.
static bf16 *g_cx = nullptr; static float* g_cf = nullptr; static size_t g_ccap = 0;
int vvn_connector(const bf16* x, bf16* out, int T, int Cin, int H, const bf16* w1, const bf16* b1, const bf16* normw, const bf16* w2, const bf16* b2, float eps) {
    if (!g_blas) return -1;
    const size_t need = (size_t)T * H;
    if (need > g_ccap) {
        if (g_cx) { CU(cudaFree(g_cx)); CU(cudaFree(g_cf)); }
        g_cx = nullptr; g_cf = nullptr; g_ccap = 0;
        CU(cudaMalloc(&g_cx, 2 * need * sizeof(bf16))); CU(cudaMalloc(&g_cf, need * sizeof(float))); g_ccap = need;
    }
    bf16 *a = g_cx, *nx = g_cx + need;
    BL(gemm_f32(x, w1, g_cf, T, H, Cin));
    k_bias_once<<<GRID(need)>>>(g_cf, b1, a, (int)need, H);
    k_rmsnorm<<<T, 256>>>(a, normw, nx, H, eps);
    BL(gemm_f32(nx, w2, g_cf, T, H, H));
    k_bias_once<<<GRID(need)>>>(g_cf, b2, out, (int)need, H);
    CU(cudaGetLastError());
    return 0;
}

}  // extern "C"
