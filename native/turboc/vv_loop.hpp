// SPDX-License-Identifier: MIT
// vv_loop.hpp: the host-side arithmetic of the generation loop, header only, no dependencies.
//   sample_token   one token from the valid tokens' logits, as the Python loop picks it: temperature, top-p (transformers'
//                  TemperatureLogitsWarper and TopPLogitsWarper), softmax, then vv_fast.row_multinomial's inverse CDF with
//                  one uniform draw. All in float32, the precision the Python loop samples in.
//   solver_tables  the diffusion solver as tables: the timesteps and sigmas DPMSolverMultistepScheduler.set_timesteps(S)
//                  gives for the cosine schedule, and each step as five coefficients (prev = a x + b g + c m_prev;
//                  m = d x + e g; x the sample, g the guided model output, m the solver's stored x0 prediction), for
//                  dpmsolver++ / midpoint / order 2 / v-prediction / final sigma zero, the checkpoint's configuration.
//   tail_loud      vv_fast's tail-hold test on the last chunk of audio.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vv {

inline void softmax_f32(const float* x, float* p, int n) {
    float m = -INFINITY;
    for (int i = 0; i < n; ++i) m = std::max(m, x[i]);
    float t = 0.f;
    for (int i = 0; i < n; ++i) { p[i] = std::exp(x[i] - m); t += p[i]; }
    for (int i = 0; i < n; ++i) p[i] /= t;
}

// logits[n]: the valid tokens' logits in ascending token-id order (the order of the vocabulary, which the cumulative sum
// follows). u: uniform on [0, 1). do_sample false: the largest logit (the first of equals). Returns the index of the token,
// or -1 when the logits are not a distribution (a NaN, +inf, or nothing finite).
// top_p is a double because the reference keeps it as one: transformers computes 1 - top_p in float64 and torch then compares
// in float32, so the threshold is float32(1 - top_p). 1 - float32(top_p) is another number (0.95: 0.0500000119 against 0.0500000007).
inline int sample_token(const float* logits, int n, bool do_sample, float temperature, double top_p, float u) {
    const int MAXN = 16;
    if (n < 1 || n > MAXN) return -1;
    float s[MAXN], p[MAXN];
    for (int i = 0; i < n; ++i) { if (std::isnan(logits[i]) || logits[i] == INFINITY) return -1; s[i] = logits[i]; }
    if (!do_sample) { int b = 0; for (int i = 1; i < n; ++i) if (s[i] > s[b]) b = i; return std::isfinite(s[b]) ? b : -1; }
    if (temperature != 1.0f) for (int i = 0; i < n; ++i) s[i] = s[i] / temperature;
    if (top_p < 1.0) {
        // ascending by score; a token goes while the cumulative probability up to and including it is <= 1 - top_p;
        // the most probable token always stays
        int ord[MAXN];
        for (int i = 0; i < n; ++i) ord[i] = i;
        std::stable_sort(ord, ord + n, [&](int a, int b) { return s[a] < s[b]; });
        float sp[MAXN], srt[MAXN];
        for (int i = 0; i < n; ++i) srt[i] = s[ord[i]];
        softmax_f32(srt, sp, n);
        const float thr = (float)(1.0 - top_p);
        float cum = 0.f;
        for (int k = 0; k < n - 1; ++k) { cum += sp[k]; if (cum <= thr) s[ord[k]] = -INFINITY; }
    }
    softmax_f32(s, p, n);
    float cdf[MAXN], c = 0.f;
    for (int i = 0; i < n; ++i) { c += p[i]; cdf[i] = c; }
    const float tot = cdf[n - 1];
    if (!std::isfinite(tot) || !(tot > 0.f)) return -1;
    const float x = u * tot;
    int idx = n, last = n;
    for (int i = 0; i < n; ++i) if (cdf[i] > x) { idx = i; break; }      // searchsorted(cdf, x, right=True)
    for (int i = 0; i < n; ++i) if (cdf[i] >= tot) { last = i; break; }  // searchsorted(cdf, tot, right=False)
    return std::min(idx, last);
}

struct Solver {
    std::vector<long long> timesteps;   // S
    std::vector<float> sigmas;          // S + 1, the last is 0
    std::vector<float> coef;            // S * 5: a, b, c, d, e
};

inline Solver solver_tables(int steps, int train = 1000) {
    Solver r;
    // betas_for_alpha_bar (cosine, max_beta 0.999) in float64, stored float32; alphas = 1 - betas in float32
    std::vector<float> sig(train);
    auto ab = [](double t) { const double c = std::cos((t + 0.008) / 1.008 * M_PI / 2.0); return c * c; };
    double prod = 1.0;   // torch.cumprod on float32 accumulates in float64 and stores float32 (checked: 1000 of 1000 equal)
    for (int i = 0; i < train; ++i) {
        const double beta = std::min(1.0 - ab((double)(i + 1) / train) / ab((double)i / train), 0.999);
        prod *= (double)(1.0f - (float)beta);
        const float acp = (float)prod;
        sig[i] = std::sqrt((1.0f - acp) / acp);
    }
    // timestep_spacing "linspace": np.linspace(0, train - 1, S + 1).round()[::-1][:-1]
    r.timesteps.resize(steps); r.sigmas.resize(steps + 1);
    const double step = (double)(train - 1) / steps;
    for (int k = 0; k < steps; ++k) {
        const int j = steps - k;
        const double v = j == steps ? (double)(train - 1) : j * step;
        r.timesteps[k] = (long long)std::nearbyint(v);   // round half to even, as numpy
        r.sigmas[k] = sig[r.timesteps[k]];
    }
    r.sigmas[steps] = 0.f;
    auto conv = [](float sigma, float& alpha_t, float& sigma_t) { alpha_t = 1.0f / std::sqrt(sigma * sigma + 1.0f); sigma_t = sigma * alpha_t; };
    r.coef.resize((size_t)steps * 5);
    for (int k = 0; k < steps; ++k) {
        float al_s, sg_s, al_t, sg_t;
        conv(r.sigmas[k], al_s, sg_s); conv(r.sigmas[k + 1], al_t, sg_t);
        const float d = al_s, e = -sg_s;                 // convert_model_output, v-prediction: x0 = alpha x - sigma v
        const bool last = r.sigmas[k + 1] == 0.f;
        const float lam_s = std::log(al_s) - std::log(sg_s);
        float R, A, h = 0.f;
        if (last) { R = 0.f; A = -1.0f; }                 // lambda_t = +inf: exp(-h) = 0
        else { const float lam_t = std::log(al_t) - std::log(sg_t); h = lam_t - lam_s; R = sg_t / sg_s; A = al_t * (std::exp(-h) - 1.0f); }
        float a, b, c;
        if (k == 0 || k == steps - 1) { a = R - A * d; b = -A * e; c = 0.f; }   // first order: the first step, and the last (lower_order_final)
        else {
            float al_p, sg_p; conv(r.sigmas[k - 1], al_p, sg_p);
            const float lam_p = std::log(al_p) - std::log(sg_p), h0 = lam_s - lam_p, r0 = h0 / h, w = A * (1.0f + 0.5f / r0);
            a = R - w * d; b = -w * e; c = 0.5f * A / r0;
        }
        float* q = &r.coef[(size_t)k * 5]; q[0] = a; q[1] = b; q[2] = c; q[3] = d; q[4] = e;
    }
    return r;
}

// vv_fast._tail_loud: is the RMS of the chunk's last 480 samples above db (default -60)?
inline bool tail_loud(const float* chunk, int n, float db = -60.0f) {
    const int k = std::min(n, 480);
    if (k < 1) return false;
    float acc = 0.f;
    for (int i = n - k; i < n; ++i) acc += chunk[i] * chunk[i];
    return 20.0f * std::log10(std::sqrt(acc / k) + 1e-9f) > db;
}

}  // namespace vv
