// SPDX-License-Identifier: MIT
// vv_wav.hpp: wav files in and out, and the voice clip's level normalisation, header only, no dependencies.
//   read_wav      RIFF/WAVE with integer PCM (8, 16, 24, 32 bit) or IEEE float (32, 64 bit) samples, any channel count;
//                 channels are averaged to mono. Samples come out as float32 in [-1, 1), integers divided by 2^(bits-1), which
//                 is what libsndfile (and so librosa.load) returns for them. The sample rate is returned, not changed.
//   db_normalize  VibeVoice's AudioNormalizer: scale the clip to -25 dBFS RMS, then divide by (peak + 1e-6) only if the peak
//                 exceeds 1. In float32, with numpy's own summation order, so that the result is numpy's bit for bit.
//   write_wav16   mono 16-bit PCM.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace vv {

struct Wav { int rate = 0, channels = 0, bits = 0; bool is_float = false; std::vector<float> x; };

inline Wav read_wav(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("vv_wav: cannot open " + path);
    std::vector<uint8_t> b;
    { uint8_t buf[1 << 16]; size_t k; while ((k = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + k); }
    fclose(f);
    auto u16 = [&](size_t o) { return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8); };
    auto u32 = [&](size_t o) { return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8) | ((uint32_t)b[o + 2] << 16) | ((uint32_t)b[o + 3] << 24); };
    if (b.size() < 12 || memcmp(&b[0], "RIFF", 4) || memcmp(&b[8], "WAVE", 4)) throw std::runtime_error("vv_wav: not a RIFF/WAVE file: " + path);
    Wav w; int fmt = 0, align = 0; size_t dpos = 0, dlen = 0; bool have_fmt = false;
    for (size_t o = 12; o + 8 <= b.size();) {
        const uint32_t len = u32(o + 4); const size_t body = o + 8;
        if (!memcmp(&b[o], "fmt ", 4)) {
            if (len < 16 || body + 16 > b.size()) throw std::runtime_error("vv_wav: bad fmt chunk: " + path);
            fmt = (int)u16(body); w.channels = (int)u16(body + 2); w.rate = (int)u32(body + 4); align = (int)u16(body + 12); w.bits = (int)u16(body + 14);
            if (fmt == 0xFFFE) { if (len < 26 || body + 26 > b.size()) throw std::runtime_error("vv_wav: bad extensible fmt chunk: " + path); fmt = (int)u16(body + 24); }
            have_fmt = true;
        } else if (!memcmp(&b[o], "data", 4)) {
            dpos = body; dlen = std::min<size_t>(len, b.size() - body); break;
        }
        o = body + len + (len & 1);
    }
    if (!have_fmt || !dpos) throw std::runtime_error("vv_wav: no fmt or data chunk: " + path);
    if (fmt != 1 && fmt != 3) throw std::runtime_error("vv_wav: only integer PCM and IEEE float wav files are read: " + path);
    w.is_float = fmt == 3;
    const int bytes = w.bits / 8;
    if (w.channels < 1 || bytes < 1 || w.bits % 8 || align != bytes * w.channels || (fmt == 3 && bytes != 4 && bytes != 8) || (fmt == 1 && bytes > 4))
        throw std::runtime_error("vv_wav: unsupported sample format: " + path);
    const size_t n = dlen / align; w.x.resize(n);
    for (size_t i = 0; i < n; ++i) {
        float acc[2] = {0.f, 0.f}; float mono = 0.f;
        for (int c = 0; c < w.channels; ++c) {
            const uint8_t* p = &b[dpos + i * align + (size_t)c * bytes]; float v;
            if (fmt == 3) { if (bytes == 4) memcpy(&v, p, 4); else { double d; memcpy(&d, p, 8); v = (float)d; } }
            else if (bytes == 1) v = ((int)p[0] - 128) / 128.0f;
            else if (bytes == 2) v = (int16_t)(p[0] | (p[1] << 8)) / 32768.0f;
            else if (bytes == 3) { int32_t s = (int32_t)((uint32_t)p[0] << 8 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 24) >> 8; v = s / 8388608.0f; }
            else { int32_t s = (int32_t)u32(dpos + i * align + (size_t)c * bytes); v = (float)(s / 2147483648.0); }
            if (c < 2) acc[c] = v;
            mono += v;
        }
        w.x[i] = w.channels == 1 ? acc[0] : w.channels == 2 ? (acc[0] + acc[1]) / 2.0f : mono / (float)w.channels;
    }
    return w;
}

// numpy's pairwise summation of float32 (numpy/_core/src/umath/loops_utils.h.src), which np.mean and np.sum use.
inline float np_pairwise_sum(const float* a, size_t n) {
    if (n < 8) { float r = 0.f; for (size_t i = 0; i < n; ++i) r += a[i]; return r; }
    if (n <= 128) {
        float r[8]; for (int k = 0; k < 8; ++k) r[k] = a[k];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8) for (int k = 0; k < 8; ++k) r[k] += a[i + k];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2; n2 -= n2 % 8;
    return np_pairwise_sum(a, n2) + np_pairwise_sum(a + n2, n - n2);
}

inline void db_normalize(std::vector<float>& x, float target_db = -25.0f, float eps = 1e-6f) {
    if (x.empty()) return;
    std::vector<float> sq(x.size());
    for (size_t i = 0; i < x.size(); ++i) sq[i] = x[i] * x[i];
    const float rms = std::sqrt(np_pairwise_sum(sq.data(), sq.size()) / (float)x.size());
    const float scalar = (float)std::pow(10.0, (double)target_db / 20.0) / (rms + eps);
    float peak = 0.f;
    for (auto& v : x) { v *= scalar; peak = std::max(peak, std::fabs(v)); }
    if (peak > 1.0f) { const float d = peak + eps; for (auto& v : x) v /= d; }
}

inline void write_wav16(const std::string& path, const float* x, size_t n, int rate) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("vv_wav: cannot write " + path);
    auto put32 = [&](uint32_t v) { uint8_t q[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)}; fwrite(q, 1, 4, f); };
    auto put16 = [&](uint32_t v) { uint8_t q[2] = {(uint8_t)v, (uint8_t)(v >> 8)}; fwrite(q, 1, 2, f); };
    const uint32_t bytes = (uint32_t)(n * 2);
    fwrite("RIFF", 1, 4, f); put32(36 + bytes); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); put32(16); put16(1); put16(1); put32((uint32_t)rate); put32((uint32_t)rate * 2); put16(2); put16(16);
    fwrite("data", 1, 4, f); put32(bytes);
    std::vector<int16_t> s(n);
    for (size_t i = 0; i < n; ++i) { const float v = std::nearbyint(x[i] * 32768.0f); s[i] = (int16_t)std::max(-32768.0f, std::min(32767.0f, v)); }
    fwrite(s.data(), 2, n, f);
    if (fclose(f) != 0) throw std::runtime_error("vv_wav: write failed: " + path);
}

}  // namespace vv
