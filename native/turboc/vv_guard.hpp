// vv_guard.hpp: the rollback guards of vibevoice_turbo/vv_rollback.py (class Watch, batch 1) as host code. No GPU, no
// dependencies. The reference is the Python file: every rule, constant and message here is a translation of it, in the same
// order, in float64 as numpy computes it, so that the same audio gives the same decisions. What is NOT here: the gap guard
// (off in production), the AST classifier, BatchWatch, heal's carry-out.
//
//   Watch            one take's watcher: append() the audio as it is decoded, tick(step) at the top of every loop step,
//                    push() when tick says SAVE, end_cliff() where the model picks speech_end, report_json() at the end.
//                    Modes: "dry" (detect and log), "replay" (one forced rollback with the stream kept: the test that a
//                    snapshot holds all the loop state), "live" (detection-driven rollback with a fresh stream).
//   scan()           the guards over a finished take, as vv_rollback.scan().
//   clip_floor / clip_lead / floor_limits / lead_limits   the per-voice limits from the reference clips.
//
// Numerics that are reproduced on purpose: numpy's pairwise summation (frame levels), Python's round(x, 2), scipy's
// sosfilt recurrence and its butter(4, 60 Hz, high-pass, fs 24000) coefficients, maximum_filter1d / median_filter with
// reflected edges, np.roll's wrap. The FFT is a plain radix-2 one, not numpy's: spectra differ in the last bits.
// Compile without floating-point contraction (-ffp-contract=off): a fused multiply-add changes the frame levels.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace vvg {

// ---------------------------------------------------------------- small numpy / Python equivalents
inline std::string fs(const char* fmt, ...) {
    char b[512]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap); return std::string(b);
}
// Python's round(v, 2): correctly rounded to two decimals, then the nearest double of that decimal.
inline double round2(double v) { char b[64]; snprintf(b, sizeof b, "%.2f", v); return strtod(b, nullptr); }
inline long fdiv(long a, long b) { long q = a / b; if ((a % b != 0) && ((a < 0) != (b < 0))) --q; return q; }
// numpy's pairwise sum of n contiguous float64 values (np.add.reduce along a contiguous axis).
inline double pw_sum(const double* a, size_t n) {
    if (n < 8) { double r = 0.0; for (size_t i = 0; i < n; ++i) r += a[i]; return r; }
    if (n <= 128) {
        double r[8]; for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8) for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2; n2 -= n2 % 8;
    return pw_sum(a, n2) + pw_sum(a + n2, n - n2);
}
// 20 * log10(sqrt(mean(x ** 2)) + 1e-9) of n samples, float64 arithmetic
inline double level_db(const float* x, size_t n, std::vector<double>& tmp) {
    tmp.resize(n); for (size_t i = 0; i < n; ++i) { const double v = x[i]; tmp[i] = v * v; }
    return 20.0 * std::log10(std::sqrt(pw_sum(tmp.data(), n) / (double)n) + 1e-9);
}
inline double level_db(const double* x, size_t n, std::vector<double>& tmp) {
    tmp.resize(n); for (size_t i = 0; i < n; ++i) tmp[i] = x[i] * x[i];
    return 20.0 * std::log10(std::sqrt(pw_sum(tmp.data(), n) / (double)n) + 1e-9);
}
inline double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end()); const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}
inline std::vector<double> hanning(int M) {   // np.hanning
    std::vector<double> w(M);
    for (int i = 0; i < M; ++i) { const double n = (double)(1 - M + 2 * i); w[i] = 0.5 + 0.5 * std::cos(M_PI * n / (double)(M - 1)); }
    return w;
}
// |rfft(x)|^2 for a power-of-two length
struct Fft {
    int n = 0; std::vector<double> cs, sn, re, im; std::vector<int> rev;
    void init(int N) {
        n = N; cs.resize(N / 2); sn.resize(N / 2); rev.resize(N); re.resize(N); im.resize(N);
        for (int i = 0; i < N / 2; ++i) { cs[i] = std::cos(-2.0 * M_PI * i / N); sn[i] = std::sin(-2.0 * M_PI * i / N); }
        int bits = 0; while ((1 << bits) < N) ++bits;
        for (int i = 0; i < N; ++i) { int r = 0; for (int b = 0; b < bits; ++b) if (i & (1 << b)) r |= 1 << (bits - 1 - b); rev[i] = r; }
    }
    void power(const double* x, double* P) {   // P[0 .. n/2]
        for (int i = 0; i < n; ++i) { re[rev[i]] = x[i]; im[rev[i]] = 0.0; }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len / 2, st = n / len;
            for (int i = 0; i < n; i += len)
                for (int k = 0; k < half; ++k) {
                    const double wr = cs[k * st], wi = sn[k * st];
                    const double ur = re[i + k], ui = im[i + k], vr = re[i + k + half] * wr - im[i + k + half] * wi, vi = re[i + k + half] * wi + im[i + k + half] * wr;
                    re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + half] = ur - vr; im[i + k + half] = ui - vi;
                }
        }
        for (int i = 0; i <= n / 2; ++i) P[i] = re[i] * re[i] + im[i] * im[i];
    }
};
// scipy.signal.sosfilt with butter(4, 60, btype="highpass", fs=24000, output="sos"), from a zero state
inline void highpass60(const float* x, size_t n, std::vector<double>& y) {
    static const double S[2][6] = {
        {0x1.f599560fb27d2p-1, -0x1.f599560fb27d2p+0, 0x1.f599560fb27d2p-1, 1.0, -0x1.f89d31fa92350p+0, 0x1.f15a4496556cap-1},
        {1.0, -2.0, 1.0, 1.0, -0x1.fce0c4fb68a55p+0, 0x1.f9e1af8cf8d42p-1}};
    double z[2][2] = {{0, 0}, {0, 0}}; y.resize(n);
    for (size_t i = 0; i < n; ++i) {
        double v = x[i];
        for (int s = 0; s < 2; ++s) {
            const double xn = v;
            v = S[s][0] * xn + z[s][0];
            z[s][0] = S[s][1] * xn - S[s][4] * v + z[s][1];
            z[s][1] = S[s][2] * xn - S[s][5] * v;
        }
        y[i] = v;
    }
}
inline std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += (char)c; } else if (c < 0x20) o += fs("\\u%04x", c); else o += (char)c; }
    return o + "\"";
}
inline std::string first_word(const std::string& r) { const size_t p = r.find(' '); return p == std::string::npos ? r : r.substr(0, p); }
inline bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

// ---------------------------------------------------------------- per-voice limits (floor_limits, lead_limits)
struct OptD { bool has = false; double v = 0; OptD() {} OptD(double x) : has(true), v(x) {} };
inline std::string jnum(const OptD& d) { return d.has ? fs("%.17g", d.v) : std::string("null"); }

struct VoiceStat { std::string voice; OptD a, b; double clip_s = 0; };
struct FloorLimits {   // floor_limits(): the dict Watch(floor=...) takes
    std::string applied = "fixed"; double limit_db[2] = {-60.0, -70.0}; OptD margin_db; std::vector<VoiceStat> voices;
    std::string json(int fires = -1) const {
        std::string o = "{\"applied\": " + json_str(applied) + fs(", \"limit_db\": [%.17g, %.17g], \"fixed_db\": [-60.0, -70.0], \"margin_db\": ", limit_db[0], limit_db[1]) + jnum(margin_db) + ", \"voices\": [";
        for (size_t i = 0; i < voices.size(); ++i) o += std::string(i ? ", " : "") + "{\"voice\": " + json_str(voices[i].voice) + ", \"floor_db\": [" + jnum(voices[i].a) + ", " + jnum(voices[i].b) + fs("], \"clip_s\": %.17g}", voices[i].clip_s);
        o += "]"; if (fires >= 0) o += fs(", \"fires\": %d", fires);
        return o + "}";
    }
};
struct LeadLimits {    // lead_limits(): the dict Watch(lead=...) takes
    std::string mode = "strict", applied = "fixed"; OptD limit_db = OptD(-50.0), margin_db; std::vector<VoiceStat> voices;
    std::string json(int fires = -1) const {
        std::string o = "{\"mode\": " + json_str(mode) + ", \"applied\": " + json_str(applied) + ", \"limit_db\": " + jnum(limit_db) + ", \"fixed_db\": -50.0, \"margin_db\": " + jnum(margin_db) + ", \"voices\": [";
        for (size_t i = 0; i < voices.size(); ++i) o += std::string(i ? ", " : "") + "{\"voice\": " + json_str(voices[i].voice) + ", \"lead_db\": " + jnum(voices[i].a) + fs(", \"clip_s\": %.17g}", voices[i].clip_s);
        o += "]"; if (fires >= 0) o += fs(", \"fires\": %d", fires);
        return o + "}";
    }
};
// _load_voice: a 24 kHz mono clip scaled as upstream's AudioNormalizer scales it (RMS to -25 dBFS, then down if a sample would
// clip), in the precision numpy 2 gives that expression: float32 samples times a float64 scale, rounded to float32 at the end.
inline std::vector<float> norm_voice(const std::vector<float>& x) {
    std::vector<double> t(x.size()); for (size_t i = 0; i < x.size(); ++i) { const double v = x[i]; t[i] = v * v; }
    const double ms = x.empty() ? NAN : pw_sum(t.data(), t.size()) / (double)t.size();
    const double sc = std::pow(10.0, -25.0 / 20) / (std::sqrt(ms) + 1e-6);
    double m = 0.0; for (size_t i = 0; i < x.size(); ++i) { t[i] = (double)x[i] * sc; m = std::max(m, std::fabs(t[i])); }
    std::vector<float> o(x.size());
    for (size_t i = 0; i < x.size(); ++i) o[i] = (float)(m > 1.0 ? t[i] / (m + 1e-6) : t[i]);
    return o;
}
inline std::vector<std::pair<int, int>> runs(const std::vector<char>& m, int lo, int hi) {   // _runs(m[lo:hi]), positions relative to lo
    std::vector<std::pair<int, int>> r; int s = -1;
    for (int i = lo; i < hi; ++i) { if (m[i] && s < 0) s = i; if (!m[i] && s >= 0) { r.push_back({s - lo, i - lo}); s = -1; } }
    if (s >= 0) r.push_back({s - lo, hi - lo});
    return r;
}
struct ClipFloor { OptD rule1, rule2; double s = 0; };
inline ClipFloor clip_floor(const std::vector<float>& x) {   // x: already normalised (norm_voice) for a reference clip
    const int h = 480, k = 250; const long n = (long)x.size() / h; ClipFloor c; c.s = round2((double)x.size() / 24000);
    if (n == 0) return c;
    std::vector<double> db(n), tmp; for (long i = 0; i < n; ++i) db[i] = level_db(&x[i * h], h, tmp);
    double g1, g2;
    if (n < k) g1 = g2 = *std::min_element(db.begin(), db.end());
    else {
        std::vector<double> w(n - k + 1); for (long i = 0; i + k <= n; ++i) w[i] = *std::min_element(db.begin() + i, db.begin() + i + k);
        g1 = *std::max_element(w.begin(), w.end());
        if ((long)w.size() > k) { g2 = -INFINITY; for (size_t i = k; i < w.size(); ++i) g2 = std::max(g2, std::min(w[i], w[i - k])); } else g2 = g1;
    }
    c.rule1 = OptD(round2(g1)); c.rule2 = OptD(round2(g2)); return c;
}
struct ClipLead { OptD lead; std::vector<std::vector<double>> sounds; double s = 0; };
inline ClipLead clip_lead(const std::vector<float>& x) {
    const double LEAD_ON = -35, LEAD_AIR = -50, LEAD_SOUND_MIN = 0.05; const int LEAD_ONRUN = 6, gap = 8;
    const int h = 240; const int n = (int)(x.size() / h); ClipLead c; c.s = round2((double)x.size() / 24000);
    if (n == 0) return c;
    std::vector<double> db(n), tmp; for (int i = 0; i < n; ++i) db[i] = level_db(&x[(size_t)i * h], h, tmp);
    std::vector<char> on(n), air(n); for (int i = 0; i < n; ++i) { on[i] = db[i] > LEAD_ON; air[i] = db[i] > LEAD_AIR; }
    std::vector<std::pair<int, int>> words; for (auto& r : runs(on, 0, n)) if (r.second - r.first >= LEAD_ONRUN) words.push_back(r);
    for (size_t k = 0; k < words.size(); ++k) {
        const int o = words[k].first, p = k ? words[k - 1].second : 0;
        int a = o; while (a > p && db[a - 1] > LEAD_AIR) --a;
        int b = p;
        if (k) {
            while (b < a && db[b] > LEAD_AIR) ++b;
            for (;;) { auto s = runs(air, b, a); if (!s.empty() && s[0].first < gap) b += s[0].second; else break; }
        }
        for (auto& se : runs(air, b, a)) {
            const double m = *std::max_element(db.begin() + b + se.first, db.begin() + b + se.second);
            if ((double)(se.second - se.first) / 100 >= LEAD_SOUND_MIN && m <= LEAD_ON)
                c.sounds.push_back({round2((double)(b + se.first) / 100), round2((double)(se.second - se.first) / 100), round2(m)});
        }
    }
    if (!c.sounds.empty()) { double m = -INFINITY; for (auto& s : c.sounds) m = std::max(m, s[2]); c.lead = OptD(m); }
    return c;
}
struct Voice { std::string name; std::vector<float> x; };   // a reference clip: 24 kHz mono, as read (not normalised)
// From each clip's own statistics (clip_floor / clip_lead of the normalised clip), so an engine can keep them per voice file.
inline FloorLimits floor_limits_from(const std::vector<std::string>& names, const std::vector<ClipFloor>& st, bool on = true, double margin = 5.0) {
    FloorLimits L; if (!on || st.empty()) return L;
    L.margin_db = OptD(margin); bool any1 = false, any2 = false; double m1 = -INFINITY, m2 = -INFINITY;
    for (size_t i = 0; i < st.size(); ++i) {
        const ClipFloor& f = st[i]; VoiceStat s; s.voice = names[i]; s.a = f.rule1; s.b = f.rule2; s.clip_s = f.s; L.voices.push_back(s);
        if (f.rule1.has) { any1 = true; m1 = std::max(m1, f.rule1.v); }
        if (f.rule2.has) { any2 = true; m2 = std::max(m2, f.rule2.v); }
    }
    if (any1) L.limit_db[0] = std::max(-60.0, round2(m1 + margin));
    if (any2) L.limit_db[1] = std::max(-70.0, round2(m2 + margin));
    L.applied = (L.limit_db[0] != -60.0 || L.limit_db[1] != -70.0) ? "voice" : "fixed";
    return L;
}
// limit: "strict", "off", or a margin in dB as text ("8")
inline LeadLimits lead_limits_from(const std::vector<std::string>& names, const std::vector<ClipLead>& st, const std::string& limit = "8") {
    LeadLimits L;
    if (limit == "off") { L.mode = "off"; L.applied = "off"; L.limit_db = OptD(); return L; }
    if (limit == "strict") return L;
    char* end = nullptr; const double m = strtod(limit.c_str(), &end);
    if (end == limit.c_str() || *end || !std::isfinite(m)) throw std::runtime_error("lead-in limit \"" + limit + "\": expected \"strict\", \"off\" or a margin in dB");
    L.mode = "margin"; L.margin_db = OptD(m);
    if (st.empty()) return L;
    bool any = false; double mx = -INFINITY;
    for (size_t i = 0; i < st.size(); ++i) {
        const ClipLead& f = st[i]; VoiceStat s; s.voice = names[i]; s.a = f.lead; s.clip_s = f.s; L.voices.push_back(s);
        if (f.lead.has) { any = true; mx = std::max(mx, f.lead.v); }
    }
    const double lim = any ? std::max(-50.0, round2(mx + m)) : -50.0;
    L.limit_db = OptD(lim); L.applied = lim != -50.0 ? "voice" : "fixed";
    return L;
}
inline FloorLimits floor_limits(const std::vector<Voice>& voices, bool on = true, double margin = 5.0) {
    std::vector<std::string> nm; std::vector<ClipFloor> st;
    if (on) for (auto& v : voices) { nm.push_back(v.name); st.push_back(clip_floor(norm_voice(v.x))); }
    return floor_limits_from(nm, st, on, margin);
}
inline LeadLimits lead_limits(const std::vector<Voice>& voices, const std::string& limit = "8") {
    std::vector<std::string> nm; std::vector<ClipLead> st;
    if (limit != "off" && limit != "strict") for (auto& v : voices) { nm.push_back(v.name); st.push_back(clip_lead(norm_voice(v.x))); }
    return lead_limits_from(nm, st, limit);
}

// ---------------------------------------------------------------- the watcher
struct Issue { double t0 = 0, t1 = 0; std::string rule; };
struct Event { double t = 0; std::string why, what; };
struct Snap { int id = -1; long step = 0, nbuf = 0, redone = 0; double t = 0; };
struct Hit { bool ok = false; double onset = 0; std::string rule; Hit() {} Hit(double o, const std::string& r) : ok(true), onset(o), rule(r) {} };
// heal: a RESTORE after which the take continues under a NEW watcher (heal_adopt below); the reference carries the row out of its call here
struct Cmd { enum Kind { NONE, SAVE, RESTORE, STOP } kind = NONE; Snap snap; bool keep_rng = false, heal = false; };

struct Watch {
    static constexpr int SR = 24000, F = 50;
    // class constants of the reference; SAVE_EVERY and BACK are what examples/serve.py sets them to when the engine drives it
    int SAVE_EVERY = 8, CHECK_EVERY = 4, MAX_TRIES = 3; double WIN = 5.0, BACK = 2.0, DEAD_CAP = 2.0, DEAD_KEEP = 0.8, INC_S = 8.0;
    bool GIVE_UP = true; double REDONE_CAP = 0.25, REDONE_MIN = 10.0;
    const double CLICK_Q = -48.0, CLICK_D = 20.0, CLICK_RISE = 3.0; const int CLICK_MAX = 10, CLICK_QUIET = 15;
    const double DROP_HI = -40.0, DROP_LO = -80.0, DROP_BACK_LV = -50.0; const int DROP_BACK = 45, DROP_H = 160;
    const int MUS_N = 4096, MUS_HOP = 1024, MUS_LINES = 6; const double MUS_HOLD = 0.6, MUS_SMIN = -20;
    const double TONE_RATIO = 0.85, TONE_HARM = -25, TONE_LV = -45, TONE_S = 0.25;
    const double QC_LV = -38, QC_FLOOR = -85, QC_PROM = 10; const int QC_LINES = 3;
    const double CLIFF_HI = -40.0, CLIFF_LO = -80.0; const int CLIFF_RUN = 45, CLIFF_FRAMES = 3, CLIFF_H = 160, CLIFF_LOOK = 60, CLIFF_HOLDS = 6;
    const double LEAD_F0 = -45, LEAD_AIR = -50, LEAD_ON = -35, LEAD_MAXON = 2.0, LEAD_MIN = 0.08, LEAD_RISE = 0.3; const int LEAD_ONRUN = 6, LEAD_TRIES = 6;
    const double SPEECH_S = 1.0; const int SPEECH_PEAK = -30, SPEECH_FLOOR = -60, SPEECH_TRIES = 5;
    const double MUS_DEPTHS[3] = {2.0, 5.0, 10.0}; const double MUS_INC_S = 30.0; const int MUS_TOTAL = 8;

    std::string mode = "dry"; unsigned long long seed = 1234; long force_at = -1; int force_back = 40;
    std::function<void(const std::string&)> log = [](const std::string&) {};
    std::function<void(const std::string& name, const float* x, size_t n)> keep;   // a rejected attempt, to be heard (optional)
    std::set<std::string> guards; FloorLimits floor; LeadLimits lead; double FLOOR1 = -60, FLOOR2 = -70; OptD LEAD_LIMIT = OptD(-50.0);
    // state
    std::vector<float> buf; std::vector<double> dbs; long dbn = 0;
    std::vector<Snap> snaps; std::map<double, int> tries; std::vector<Event> events; std::vector<Issue> issues;
    double immune_until = 0.0; int rollbacks = 0; bool forced = false; long steps = 0, redone = 0, cur = 0;
    OptD anchor; bool gave = false; double gave_t = 0; std::string gave_why; double redone_s = 0.0;
    int inc_n = 0; double inc_onset = 0.0;
    long low_from = 0; int low_run = 0; long click_from = 0, drop_from = 1;
    long mus_from = 0; std::vector<std::vector<char>> mus_hist, qc_hist; long tone_a = -1; std::vector<double> tone_f;
    bool lead_done = false, speech_done = false; int nospeech_n = 0; std::string stopped, error; bool has_stopped = false, has_error = false;
    int reseeds = 0;
    long cliff_from = 1; Hit cliff_pending; int cliff_holds = 0;
    int mus_n = 0, mus_total = 0; OptD mus_anchor; double mus_redone_s = 0.0, mus_onset = 0.0; bool mus_done = false;
    int lead_n = 0; bool lead_left = false, lead_bad = false;
    // AST music classifier (chunk G5; vv_rollback.Watch._ast): callback scores last AST_WIN_S of audio once per AST_EVERY_S.
    double AST_THR = 0.15, AST_WIN_S = 2.0, AST_EVERY_S = 1.0;
    long ast_from = 0; double ast_s = 0.0; std::function<double(const float*, int)> ast_fn;
    // heal: when this watcher gives up, the take is continued from its deepest retry point under a new watcher instead of being
    // accepted (the reference: the row is carried out and finished alone at batch 1). split: the replay test's forced rollback
    // heals too. healed_from: for a heal's watcher, the seconds of audio it adopted (0 = none: a fresh take).
    bool heal = false, split = false, is_heal = false; double healed_from = 0.0;
    // scratch
    std::vector<double> tmp_, y_, hann2048_, hann4096_, P_, S_, win_; Fft fft2048_, fft4096_; bool init_ = false;

    Watch() { guards = {"floor", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff"}; }
    void set_limits(const FloorLimits& f, const LeadLimits& l) { floor = f; lead = l; FLOOR1 = f.limit_db[0]; FLOOR2 = f.limit_db[1]; LEAD_LIMIT = l.limit_db; }
    bool on(const char* g) const { return guards.count(g) != 0; }
    double now_s() const { return (double)buf.size() / SR; }
    unsigned long long fresh_seed() const { return seed + 7919ULL * (unsigned long long)reseeds; }

    void append(const float* x, size_t n) { buf.insert(buf.end(), x, x + n); }
    void truncate(long n) { buf.resize((size_t)n); dbn = std::min(dbn, n / (SR / F)); }
    const std::vector<double>& frame_db() {   // dB of every whole 20 ms frame so far
        const int h = SR / F; const long n = (long)buf.size() / h;
        if ((long)dbs.size() < n) dbs.resize((size_t)n + 4096);
        for (; dbn < n; ++dbn) dbs[dbn] = level_db(&buf[(size_t)dbn * h], h, tmp_);
        return dbs;
    }

    void push(long step, int id) {
        Snap s; s.id = id; s.step = step; s.nbuf = (long)buf.size(); s.t = (double)buf.size() / SR; s.redone = redone; snaps.push_back(s);
        if (snaps.size() > 80) snaps.erase(snaps.begin());
    }

    Cmd tick(long step) {
        ++steps; cur = step;
        if (step == 0 && snaps.empty()) { Cmd c; c.kind = Cmd::SAVE; return c; }
        if (step % SAVE_EVERY == 0 && !buf.empty()) { Cmd c; c.kind = Cmd::SAVE; return c; }
        return decide(step);
    }

    std::string report_json(const std::vector<Issue>* over = nullptr, const std::string& extra = "") {
        if (lead_bad && !std::any_of(issues.begin(), issues.end(), [](const Issue& i) { return starts(i.rule, "lead-in"); })) {
            Issue i; i.rule = fs("lead-in: opening left in after %d retakes", lead_n); issues.insert(issues.begin(), i);
        }
        const std::vector<Issue>& is = over ? *over : issues;
        std::string o = std::string("{\"status\": ") + (has_error ? "\"error\"" : is.empty() ? "\"clean\"" : "\"unresolved\"") + ", \"issues\": [";
        for (size_t i = 0; i < is.size(); ++i) o += std::string(i ? ", " : "") + fs("{\"t0\": %.17g, \"t1\": %.17g, \"rule\": ", is[i].t0, is[i].t1) + json_str(is[i].rule) + ", \"fixed\": false}";
        o += "], \"error\": " + (has_error ? json_str(error) : std::string("null")) + fs(", \"rollbacks\": %d, \"redone_s\": %.17g", rollbacks, round2(redone_s + mus_redone_s));
        o += ", \"gave_up\": " + (gave ? json_str(gave_why) : std::string("null")) + ", \"guards\": [";
        { bool first = true; for (auto& g : guards) { o += std::string(first ? "" : ", ") + json_str(g); first = false; } }
        o += "], \"stopped\": " + (has_stopped ? json_str(stopped) : std::string("null"));
        o += fs(", \"music_tries\": %d, \"music_left\": %s, \"lead_tries\": %d, \"lead_left\": %s", mus_total, mus_done ? "true" : "false", lead_n, (lead_left || lead_bad) ? "true" : "false");
        int ff = 0, lf = 0; for (auto& e : events) { if (starts(e.why, "floor")) ++ff; if (starts(e.why, "lead-in")) ++lf; }
        o += ", \"floor\": " + floor.json(ff) + ", \"lead\": " + lead.json(lf) + (on("ast") ? fs(", \"ast_s\": %.3f", ast_s) : std::string()) + extra + "}";
        return o;
    }

    // Drop this take's audio and judgements after snapshot s (a rollback to s).
    void cut(const Snap& s) {
        { std::vector<Snap> v; for (auto& x : snaps) if (x.t <= s.t) v.push_back(x); snaps.swap(v); }
        truncate(s.nbuf);
        const int hh = SR / F;
        low_from = std::min(low_from, s.nbuf / hh); low_run = 0;
        click_from = std::min(click_from, std::max(0L, s.nbuf / (SR / 100) - (CLICK_MAX + CLICK_QUIET + 1)));
        drop_from = std::min(drop_from, std::max(1L, s.nbuf / DROP_H - DROP_BACK - 1));
        cliff_from = std::min(cliff_from, std::max(1L, s.nbuf / CLIFF_H - CLIFF_RUN - 1)); cliff_pending = Hit();
        ast_from = std::min(ast_from, s.nbuf);
        music_reset(s.nbuf); music_forget(s.t);
        { std::vector<Issue> v; for (auto& i : issues) if (i.t0 < s.t) v.push_back(i); issues.swap(v); }
    }

    Cmd decide(long step) {
        const bool chk = step % CHECK_EVERY == 1;
        if (mode == "live" && on("speech") && !speech_done && chk) {
            Hit g = speech(); if (g.ok) return nospeech(g.rule, now_s());
        }
        if (gave && mode == "live") {   // keep listening after giving up, so the caller gets every time code
            if (chk) {
                if (on("music")) {       // music has its own retries: another guard giving up doesn't end them
                    Hit g = music();
                    if (g.ok && g.onset >= immune_until) { Cmd r = music_act(g.onset, g.rule, now_s()); if (r.kind != Cmd::NONE) return r; }
                }
                if (on("ast")) {
                    Hit g = ast();
                    if (g.ok && g.onset >= immune_until) { Cmd r = music_act(g.onset, g.rule, now_s()); if (r.kind != Cmd::NONE) return r; }
                }
                detect(false);
            }
            return Cmd();
        }
        if (mode == "replay" && !forced && force_at >= 0 && step >= force_at) {
            Cmd r = restore(now_s() - force_back / 7.5, true, fs("forced at step %ld", step));
            if (r.kind == Cmd::RESTORE && split) r.heal = true;
            return r;
        }
        if (mode == "live" && cliff_pending.ok) return detect(true);   // end cliff: the row is held for this
        if (mode == "dry" || !chk || mode == "replay") { if (mode == "dry" && chk) detect(false); return Cmd(); }
        return detect(true);
    }

    // ---- floor
    struct Floors { bool ok = false; double f1 = 0, f2 = 0, now = 0, last_clean = 0; bool has_f2 = false, has_clean = false; };
    Floors floors() {
        Floors r; const int h = SR / F; const long n = (long)buf.size() / h; const long k = (long)(WIN * F);
        if (n == 0 || n < k) return r;
        const std::vector<double>& db = frame_db();
        r.ok = true; r.f1 = *std::min_element(db.begin() + (n - k), db.begin() + n);
        if (n >= 2 * k) { r.has_f2 = true; r.f2 = *std::min_element(db.begin() + (n - 2 * k), db.begin() + (n - k)); }
        const long lo = std::max(0L, n - 3 * k);
        for (long i = n - 1; i >= lo; --i) if (db[i] < FLOOR2) { r.has_clean = true; r.last_clean = (double)(i + 1) / F; break; }
        r.now = (double)n / F; return r;
    }

    // ---- low band: a run of >= 0.25 s of 20 ms frames above -45 dB with > 70% of the energy below 80 Hz
    Hit lowband() {
        const int h = SR / F; const long n = (long)buf.size() / h;
        for (long k = low_from; k < n; ++k) {
            if ((size_t)(k * h + 2048) > buf.size()) break;
            low_from = k + 1;
            const double lvl = level_db(&buf[(size_t)k * h], h, tmp_);
            bool hit = false;
            if (lvl > -45) {
                win_.resize(2048); for (int i = 0; i < 2048; ++i) win_[i] = (double)buf[(size_t)k * h + i] * hann2048_[i];
                P_.resize(1025); fft2048_.power(win_.data(), P_.data()); P_[0] = 0; P_[1] = 0;
                // fq < 80: bins 0 .. 6 (bin i is i * 24000 / 2048 Hz)
                hit = pw_sum(P_.data(), 7) / (pw_sum(P_.data(), 1025) + 1e-20) > 0.7;
            }
            if (hit) {
                if (++low_run == (int)(0.25 * F)) { const long a = k - low_run + 1; return Hit((double)a / F, fs("low band at %.2fs: >70%% of energy under 80 Hz for 0.25 s above -45 dB", (double)a / F)); }
            } else low_run = 0;
        }
        return Hit();
    }

    // ---- dead air: a blank inside a take has reached DEAD_CAP
    Hit deadair() {
        const int h = SR / F; const long n = (long)buf.size() / h; const long k = (long)(DEAD_CAP * F);
        if (n < k + 10) return Hit();
        const std::vector<double>& db = frame_db();
        if (*std::max_element(db.begin() + (n - k), db.begin() + n) >= -60) return Hit();
        long j = n - k;
        while (j > 0) { if (db[j - 1] >= -60) break; --j; }
        if (j == 0) return Hit();   // leading silence of the take
        const double keep_t = (double)j / F + DEAD_KEEP;
        return Hit(keep_t + BACK, fs("dead air: blank since %.2fs has reached %.1fs", (double)j / F, DEAD_CAP));
    }

    // ---- click: a short burst in a pause with a fast rise
    Hit click() {
        const int h = SR / 100; const long n = (long)buf.size() / h; const long s0 = std::max(0L, click_from - 40);
        if (n - s0 < 2 * CLICK_QUIET + 1) return Hit();
        const long pad = std::min(s0 * h, 4096L);
        highpass60(&buf[(size_t)(s0 * h - pad)], (size_t)((n - s0) * h + pad), y_);
        const double* y = y_.data() + pad; const long m = n - s0;
        std::vector<double> db(m); for (long i = 0; i < m; ++i) db[i] = level_db(y + i * h, h, tmp_);
        std::vector<char> q(m); for (long i = 0; i < m; ++i) q[i] = db[i] < CLICK_Q;
        long i = std::max(click_from - s0, (long)CLICK_QUIET);
        while (i < m) {
            if (q[i]) { ++i; continue; }
            long j = i; while (j < m && !q[j]) ++j;
            if (j - i > CLICK_MAX) { i = j; continue; }
            if (m - j < CLICK_QUIET) { click_from = s0 + i; return Hit(); }
            bool allq = true; for (long u = i - CLICK_QUIET; u < i; ++u) allq = allq && q[u]; for (long u = j; u < j + CLICK_QUIET; ++u) allq = allq && q[u];
            if (allq) {
                std::vector<double> ctx;
                for (long u = std::max(0L, i - 30); u < i; ++u) if (db[u] < CLICK_Q) ctx.push_back(db[u]);
                for (long u = j; u < std::min(m, j + 30); ++u) if (db[u] < CLICK_Q) ctx.push_back(db[u]);
                const double fl = std::max(median_of(ctx), -90.0); const double pk = *std::max_element(db.begin() + i, db.begin() + j);
                const long a0 = std::max(0L, i - 1) * h, a1 = j * h; long k = 0; double best = -1;
                for (long u = a0; u < a1; ++u) { const double v = std::fabs(y[u]); if (v > best) { best = v; k = u - a0; } }
                const double thr = std::max(0.1 * best, 4 * std::pow(10.0, fl / 20));
                long first = 0; for (long u = 0; u <= k; ++u) if (std::fabs(y[a0 + u]) >= thr) { first = u; break; }
                const double rise = (double)(k - first) / SR * 1000;
                if (pk - fl >= CLICK_D && rise <= CLICK_RISE) {
                    click_from = s0 + j; const double a = (double)(s0 + i) / 100;
                    return Hit(a, fs("click at %.2fs: %ld ms burst at %.1f dB over a %.1f dB pause, rise %.1f ms", a, (j - i) * 10, pk, fl, rise));
                }
            }
            i = j;
        }
        click_from = s0 + std::max(m - CLICK_QUIET, 0L);
        return Hit();
    }

    // ---- dropout: the speech stops dead between two 6.7 ms frames and comes back within 0.3 s
    Hit dropout() {
        const int h = DROP_H; const long n = (long)buf.size() / h; const long i0 = std::max(1L, drop_from);
        if (n - i0 < 2) return Hit();
        const long m = n - i0 + 1; std::vector<double> db(m);   // db[k] is frame i0 - 1 + k
        for (long k = 0; k < m; ++k) db[k] = level_db(&buf[(size_t)((i0 - 1 + k) * h)], h, tmp_);
        for (long k = 1; k < m; ++k) {
            const double pre = db[k - 1];
            if (pre >= DROP_HI && db[k] <= DROP_LO) {
                const long a0 = k + 1, a1 = std::min(m, k + 1 + DROP_BACK); long back = -1;
                for (long u = a0; u < a1; ++u) if (db[u] >= DROP_BACK_LV) { back = u - a0; break; }
                if (back >= 0) {
                    drop_from = i0 + k; const double a = (double)((i0 - 1 + k) * h) / SR;
                    return Hit(a, fs("dropout at %.2fs: %.1f dB to %.1f dB in %d ms, sound back after %ld ms", a, pre, db[k], h * 1000 / SR, (back + 1) * h * 1000 / SR));
                }
                if (a1 - a0 < DROP_BACK) { drop_from = i0 - 1 + k; return Hit(); }
            }
        }
        drop_from = std::max(i0, n - 1);
        return Hit();
    }

    // ---- end cliff: a word cut off by a gate
    bool cliff_db(long i0, std::vector<double>& db) {
        const int h = CLIFF_H; const long n = (long)buf.size() / h;
        if (n - i0 < 1) return false;
        db.resize((size_t)(n - i0)); for (long k = 0; k < n - i0; ++k) db[k] = level_db(&buf[(size_t)((i0 + k) * h)], h, tmp_);
        return true;
    }
    bool cliff_fall(const std::vector<double>& db, long j, long& f, long& k) {
        k = j - 1; while (k > 0 && db[k] < CLIFF_HI) --k;
        if (db[k] >= CLIFF_HI && j - k < CLIFF_LOOK) { f = j - k; return true; }
        return false;
    }
    Hit endcliff() {
        if (cliff_pending.ok) { Hit g = cliff_pending; cliff_pending = Hit(); return g; }
        const long i0 = std::max(1L, cliff_from - CLIFF_LOOK - 1); std::vector<double> db;
        if (!cliff_db(i0, db)) return Hit();
        const long m = (long)db.size(); long j = std::max(1L, cliff_from - i0);
        while (j < m) {
            if (db[j] <= CLIFF_LO && !(db[j - 1] <= CLIFF_LO)) {
                long e = j; while (e < m && db[e] <= CLIFF_LO) ++e;
                if (e == m && e - j < CLIFF_RUN) { cliff_from = i0 + j; return Hit(); }
                if (e - j >= CLIFF_RUN) {
                    long f, k;
                    if (cliff_fall(db, j, f, k) && f <= CLIFF_FRAMES) {
                        cliff_from = i0 + e; const double a = (double)((i0 + k) * CLIFF_H) / SR;
                        return Hit(a, fs("end cliff at %.2fs: %.1f dB to %.1f dB in %ld ms into a gated pause", a, db[k], db[j], f * CLIFF_H * 1000 / SR));
                    }
                }
                j = e;
            }
            ++j;
        }
        cliff_from = i0 + m;
        return Hit();
    }
    Hit cliff_end_hit() {   // a cliff into the end of what has been written
        const long i0 = std::max(1L, (long)buf.size() / CLIFF_H - 200); std::vector<double> db;
        if (!cliff_db(i0, db) || db.size() < 2 || db.back() > CLIFF_LO) return Hit();
        long j = (long)db.size() - 1;
        while (j > 0 && db[j - 1] <= CLIFF_LO) --j;
        if (j == 0) return Hit();
        long f, k;
        if (!cliff_fall(db, j, f, k) || f > CLIFF_FRAMES) return Hit();
        const double a = (double)((i0 + k) * CLIFF_H) / SR;
        return Hit(a, fs("end cliff at %.2fs: %.1f dB to %.1f dB in %ld ms at the take's end", a, db[k], db[j], f * CLIFF_H * 1000 / SR));
    }
    // Called where the model picks speech_end (all audio appended). True = hold the row one more step: the next check rolls back.
    bool end_cliff() {
        if (!on("endcliff") || mode != "live") return false;
        if (cliff_pending.ok) return true;
        Hit g = cliff_end_hit(); if (!g.ok) return false;
        std::string why;
        if (gave) why = "after a give-up"; else if (g.onset < immune_until) why = "inside an accepted incident"; else if (cliff_holds >= CLIFF_HOLDS) why = fs("hold cap %d spent", CLIFF_HOLDS);
        if (!why.empty()) {
            bool dup = false; for (auto& i : issues) if (starts(i.rule, "end cliff") && std::fabs(i.t0 - round2(g.onset)) < 0.05) dup = true;
            if (!dup) { Issue i; i.t0 = round2(g.onset); i.t1 = round2(now_s()); i.rule = g.rule + " (not rolled back: " + why + ")"; issues.push_back(i); log(fs("  %6.1fs ", now_s()) + g.rule + ": not rolled back (" + why + "), reported"); }
            return false;
        }
        cliff_pending = g; ++cliff_holds; log(fs("  %6.1fs ", now_s()) + g.rule + ": holding the row for a rollback");
        return true;
    }

    // ---- music: lines held on one frequency, a pure tone, a quiet chord in a pause
    void music_reset(long nbuf) {
        const long k = (long)(MUS_HOLD * SR / MUS_HOP);
        mus_from = std::min(mus_from, std::max(0L, fdiv(nbuf - MUS_N, MUS_HOP) - k));
        mus_hist.clear(); tone_a = -1; tone_f.clear(); qc_hist.clear();
        if (nbuf < 2 * SR) { lead_done = false; lead_left = false; speech_done = false; }   // the opening is redone: judge it again
    }
    void music_forget(double t) { if (mus_anchor.has && mus_anchor.v >= t - 1e-6) { mus_anchor = OptD(); mus_n = 0; } }
    static void peaks(const std::vector<double>& S, double prom, double smin, std::vector<char>& out) {
        const int n = (int)S.size(); out.assign(n, 0); std::vector<char> pk(n); double w[17];
        auto at = [&](int i) { return S[i < 0 ? -i - 1 : i >= n ? 2 * n - i - 1 : i]; };   // scipy's "reflect"
        for (int i = 0; i < n; ++i) {
            const double mx = std::max(S[i], std::max(at(i - 1), at(i + 1)));
            for (int j = 0; j < 17; ++j) w[j] = at(i - 8 + j);
            std::nth_element(w, w + 8, w + 17);
            pk[i] = (S[i] >= mx) && (S[i] > w[8] + prom) && (S[i] > smin);
        }
        for (int i = 0; i < n; ++i) out[i] = pk[i] | pk[(i + n - 1) % n] | pk[(i + 1) % n];   // np.roll wraps
    }
    Hit music() {
        const int N = MUS_N, H = MUS_HOP; const long k = (long)(MUS_HOLD * SR / H); const long n = fdiv((long)buf.size() - N, H) + 1;
        const int b0 = 52, b1 = 853;   // 300 Hz < bin * 24000 / 4096 < 5000 Hz
        const int tlo = (int)(80 / ((double)SR / N)), thi = (int)(8000 / ((double)SR / N));
        std::vector<char> pk;
        for (long i = mus_from; i < n; ++i) {
            mus_from = i + 1;
            const float* fr = &buf[(size_t)(i * H)];
            win_.resize(N); for (int u = 0; u < N; ++u) win_[u] = (double)fr[u] * hann4096_[u];
            P_.resize(N / 2 + 1); fft4096_.power(win_.data(), P_.data());
            S_.resize(b1 - b0 + 1); for (int u = b0; u <= b1; ++u) S_[u - b0] = 10 * std::log10(P_[u] + 1e-12);
            peaks(S_, 6, MUS_SMIN, pk);
            mus_hist.push_back(pk); if ((long)mus_hist.size() > k) mus_hist.erase(mus_hist.begin());
            if ((long)mus_hist.size() == k) {
                int lines = 0; for (size_t u = 0; u < pk.size(); ++u) { bool all = true; for (auto& hh : mus_hist) all = all && hh[u]; lines += all; }
                if (lines >= MUS_LINES) { const double a = (double)((i - k + 1) * H) / SR; mus_hist.clear(); return Hit(a, fs("music at %.2fs: %d+ spectral lines held %.1f s", a, MUS_LINES, MUS_HOLD)); }
            }
            tmp_.resize(N); for (int u = 0; u < N; ++u) { const double v = fr[u]; tmp_[u] = v * v; }
            const double lv = 10 * std::log10(pw_sum(tmp_.data(), N) / (double)N + 1e-12);
            if (QC_FLOOR <= lv && lv < QC_LV) {
                std::vector<char> q; peaks(S_, QC_PROM, MUS_SMIN, q);
                qc_hist.push_back(q); if ((long)qc_hist.size() > k) qc_hist.erase(qc_hist.begin());
                if ((long)qc_hist.size() == k) {
                    int nl = 0; bool prev = false;
                    for (size_t u = 0; u < q.size(); ++u) { bool all = true; for (auto& hh : qc_hist) all = all && hh[u]; if (all && !prev) ++nl; prev = all; }
                    if (nl >= QC_LINES) { const double a = (double)((i - k + 1) * H) / SR; qc_hist.clear(); return Hit(a, fs("music (quiet chord) at %.2fs: %d lines held %.1f s in a pause", a, nl, MUS_HOLD)); }
                }
            } else qc_hist.clear();
            int j = tlo; for (int u = tlo; u < thi; ++u) if (P_[u] > P_[j]) j = u;
            const double near = pw_sum(&P_[j - 3], 7), tot = pw_sum(&P_[tlo], (size_t)(thi - tlo)) + 1e-20;
            double harm = 0; const int PL = N / 2 + 1;
            for (int hh = 2; hh <= 4; ++hh) if (hh * j + 4 < PL) harm += pw_sum(&P_[std::max(0, hh * j - 3)], (size_t)(hh * j + 4 - std::max(0, hh * j - 3)));
            const double hz = (double)j * SR / N;
            const bool hit = near / tot > TONE_RATIO && 10 * std::log10(harm / (near + 1e-20) + 1e-12) < TONE_HARM && lv > TONE_LV;
            if (hit && tone_a >= 0 && std::fabs(hz - tone_f[0]) < 20) {
                tone_f.push_back(hz);
                if ((double)((i - tone_a + 1) * H) / SR >= TONE_S) {
                    const double a = (double)(tone_a * H) / SR, f0 = median_of(tone_f); tone_a = -1; tone_f.clear();
                    return Hit(a, fs("pure tone at %.2fs: %.0f Hz held %.2f s", a, f0, TONE_S));
                }
            } else if (hit) { tone_a = i; tone_f.assign(1, hz); }
            else { tone_a = -1; tone_f.clear(); }
        }
        return Hit();
    }

    // ---- lead-in: sound before the first word
    Hit lead_in() {
        if (lead_done) return Hit();
        if (!LEAD_LIMIT.has) { lead_done = true; return Hit(); }   // limit "off": no lead-in rule fires
        if (healed_from > 0) { lead_done = true; return Hit(); }   // a heal continuation: its opening was judged before the join and cannot be redrawn here
        const int h = SR / 100;
        if ((long)buf.size() < h) return Hit();
        const double f0 = level_db(buf.data(), h, tmp_);
        if (f0 > LEAD_F0) { lead_done = true; return Hit(0.0, fs("lead-in: %.0f dB in the first 10 ms (a voice starts from silence)", f0)); }
        if (mode != "live") { lead_done = true; return Hit(); }   // the dead-air rule below judges raw takes only
        const long n = (long)buf.size() / h; const int R = LEAD_ONRUN;
        std::vector<double> db(n); for (long i = 0; i < n; ++i) db[i] = level_db(&buf[(size_t)(i * h)], h, tmp_);
        long onr = -1;
        for (long i = 0; i + R <= n; ++i) { bool all = true; for (int u = 0; u < R; ++u) all = all && db[i + u] > LEAD_ON; if (all) { onr = i; break; } }
        if (onr < 0 && (double)(n * h) / SR < LEAD_MAXON) return Hit();
        lead_done = true;
        const long e = onr < 0 ? n : onr; long a = e;
        while (a > 0 && db[a - 1] > LEAD_AIR) --a;
        if (a * 0.01 < LEAD_MIN) return Hit(0.0, fs("lead-in: sound from %.2fs, no silence before it (a voice starts from silence)", a * 0.01));
        if ((e - a) * 0.01 > LEAD_RISE) return Hit(0.0, fs("lead-in: sound from %.2fs runs %.2fs into the first word (longer than a word's rise)", a * 0.01, (e - a) * 0.01));
        const double L = LEAD_LIMIT.v; const double mx = *std::max_element(db.begin(), db.begin() + a);
        if (mx > L) return Hit(0.0, fs("lead-in: %.0f dB before the first word at %.2fs ", mx, e * 0.01) + (L == LEAD_AIR ? std::string("(should be silent)") : fs("(over this voice's %g)", L)));
        lead_bad = false;   // a clean opening was drawn
        return Hit();
    }
    Cmd lead_act(const std::string& rule, double now) {
        const bool has_start = !snaps.empty() && snaps[0].step == 0;
        if (!has_start || lead_n >= LEAD_TRIES) {
            lead_left = true; lead_done = true; lead_bad = true;
            if (!std::any_of(issues.begin(), issues.end(), [](const Issue& i) { return starts(i.rule, "lead-in"); })) {
                Issue i; i.t0 = 0.0; i.t1 = round2(now); i.rule = rule + fs(", left in after %d retakes", lead_n); issues.push_back(i);
                events.push_back({now, rule, "ACCEPTED: lead-in left in"}); log(fs("  %6.1fs ", now) + rule + fs(": accepted, left in after %d retakes", lead_n));
            }
            return Cmd();
        }
        const Snap start = snaps[0];
        ++lead_n; cut(start);
        anchor = OptD(); inc_n = 0; immune_until = 0.0;   // a restart from 0 is a fresh take
        ++rollbacks; forced = true; redone = start.redone + cur - start.step; ++reseeds;
        events.push_back({now, rule, fs("retake from 0.0s (lead-in try %d)", lead_n)}); log(fs("  %6.1fs ", now) + rule + fs(": retake from 0.0s (try %d)", lead_n));
        Cmd c; c.kind = Cmd::RESTORE; c.snap = start; c.keep_rng = false; return c;
    }

    // ---- speech: no speech-shaped sound in the take's first second
    Hit speech() {
        if (speech_done) return Hit();
        const long n = (long)(SPEECH_S * SR); const int h = SR / F;
        if ((long)buf.size() < n) return Hit();
        speech_done = true;
        const long m = (n - n % h) / h; double mx = -INFINITY, mn = INFINITY;
        for (long i = 0; i < m; ++i) { const double d = level_db(&buf[(size_t)(i * h)], h, tmp_); mx = std::max(mx, d); mn = std::min(mn, d); }
        if (mx < SPEECH_PEAK && mn > SPEECH_FLOOR)
            return Hit(0.0, fs("no speech: first %g s peaks at %.1f dB (speech reaches %d) and never falls under %d dB (quietest %.1f)", SPEECH_S, mx, SPEECH_PEAK, SPEECH_FLOOR, mn));
        return Hit();
    }
    Cmd nospeech(const std::string& why, double now) {
        ++nospeech_n;
        const bool has_start = !snaps.empty() && snaps[0].step == 0;
        if (!has_start || nospeech_n > SPEECH_TRIES) {
            if (has_start) {
                error = fs("HARD ERROR, suspect a bug in vv_rollback: no speech after %d fresh restarts (the engine should never fail 5 times in a row): ", SPEECH_TRIES) + why;
                has_error = true; stopped = error;
            } else stopped = why + " (a heal continuation: no start to restart from)";
            has_stopped = true;
            Issue i; i.t0 = 0.0; i.t1 = round2(now); i.rule = "STOPPED " + stopped; issues.push_back(i);
            events.push_back({now, why, "STOPPED: row ended"}); log(fs("  %6.1fs STOPPED: ", now) + stopped);
            Cmd c; c.kind = Cmd::STOP; return c;
        }
        const Snap start = snaps[0];
        cut(start);
        gave = false; anchor = OptD(); inc_n = 0;   // a restart from 0 is a fresh take: every guard acts again
        ++rollbacks; forced = true; redone = start.redone + cur - start.step; ++reseeds;
        events.push_back({now, why, fs("restarted from 0.0s (no-speech try %d)", nospeech_n)}); log(fs("  %6.1fs ", now) + why + fs(": restarted from 0.0s (try %d)", nospeech_n));
        Cmd c; c.kind = Cmd::RESTORE; c.snap = start; c.keep_rng = false; return c;
    }

    // ---- AST music guard (vv_rollback.Watch._ast): last AST_WIN_S once per AST_EVERY_S of new audio
    Hit ast() {
        if (!ast_fn) return Hit();
        const long n = (long)buf.size(), w = (long)(AST_WIN_S * SR), ev = (long)(AST_EVERY_S * SR);
        if (n < w || n - ast_from < ev) return Hit();
        ast_from = n;
        const auto t0 = std::chrono::steady_clock::now();
        const double s = ast_fn(buf.data() + (n - w), (int)w);
        ast_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s < AST_THR) return Hit();
        const double a = (double)(n - w) / SR;
        return Hit(a, fs("music (AST %.2f) at %.2fs: AudioSet music classes over %g in %g s", s, a, AST_THR, AST_WIN_S));
    }

    // ---- one check: every guard in the reference's order
    Cmd detect(bool act) {
        Floors r = floors();
        if (!r.ok && !(on("lowband") || on("music") || on("ast") || on("deadair") || on("lead") || on("speech") || on("click") || on("dropout") || on("endcliff"))) return Cmd();
        bool has_onset = false; double onset = 0; std::string rule; double now = now_s();
        if (on("speech")) {   // live: decide() acts on it first; here only dry mode reaches a hit
            Hit g = speech();
            if (g.ok) {
                events.push_back({now, g.rule, "would restart"}); log(fs("  [dry] %6.1fs ", now) + g.rule);
                if (gave) { Issue i; i.t0 = 0.0; i.t1 = round2(now); i.rule = g.rule; issues.push_back(i); }
            }
        }
        if (r.ok && on("floor")) {
            now = r.now;
            if (r.f1 > FLOOR1) { has_onset = true; onset = now - WIN; rule = fs("floor %.1f > %g", r.f1, FLOOR1); }
            else if (r.has_f2 && r.f1 > FLOOR2 && r.f2 > FLOOR2) { has_onset = true; onset = now - 2 * WIN; rule = fs("floors %.1f, %.1f > %g", r.f2, r.f1, FLOOR2); }
            if (has_onset && r.has_clean) { onset = r.last_clean; rule += fs("; last frame under %g dB at %.2fs", FLOOR2, r.last_clean); }
            if (has_onset && now - WIN < immune_until) has_onset = false;
        }
        std::vector<Hit> hits; if (has_onset) hits.push_back(Hit(onset, rule));
        static const char* order[] = {"lead", "lowband", "music", "ast", "deadair", "click", "dropout", "endcliff"};
        for (const char* name : order) {
            if (!on(name) || (act && !hits.empty())) continue;
            const std::string nm = name;
            auto run = [&]() -> Hit { return nm == "lead" ? lead_in() : nm == "lowband" ? lowband() : nm == "music" ? music() : nm == "ast" ? ast() : nm == "deadair" ? deadair() : nm == "click" ? click() : nm == "dropout" ? dropout() : endcliff(); };
            Hit g = run();
            if (g.ok && (nm == "lead" || g.onset >= immune_until)) hits.push_back(g);
            if ((nm == "click" || nm == "dropout" || nm == "endcliff") && !act)   // report-only modes drain every pending hit
                for (int u = 0; u < 200; ++u) { g = run(); if (!g.ok) break; if (g.onset >= immune_until) hits.push_back(g); }
        }
        if (hits.empty()) return Cmd();
        onset = hits[0].onset; rule = hits[0].rule;
        if (!act) {
            if (gave)
                for (auto& hgt : hits) {
                    const std::string kind = first_word(hgt.rule); const double t0 = round2(std::max(hgt.onset, 0.0)); bool dup = false;
                    for (auto& i : issues) if (first_word(i.rule) == kind && std::fabs(i.t0 - t0) < WIN) dup = true;
                    if (!dup) { Issue i; i.t0 = t0; i.t1 = round2(now); i.rule = hgt.rule; issues.push_back(i); }
                }
            if (events.empty() || now - events.back().t >= WIN) { events.push_back({now, rule, "would roll back"}); log(fs("  [dry] %6.1fs ", now) + rule + fs(" (onset ~%.1fs)", std::max(onset, 0.0))); }
            return Cmd();
        }
        if (starts(rule, "music") || starts(rule, "pure tone")) return music_act(onset, rule, now);
        if (starts(rule, "lead-in")) return lead_act(rule, now);
        return restore(std::max(onset, 0.0) - BACK, false, rule + fs(" at %.1fs", now));
    }

    // ---- music's own retries
    Cmd music_left(double onset, const std::string& rule, double now) {
        const double t0 = round2(std::max(onset, 0.0)); bool dup = false;
        for (auto& i : issues) if (first_word(i.rule) == first_word(rule) && std::fabs(i.t0 - t0) < WIN) dup = true;
        if (!dup) { Issue i; i.t0 = t0; i.t1 = round2(now); i.rule = rule + fs(" at %.1fs", now); issues.push_back(i); }
        return Cmd();
    }
    void keep_attempt(const Snap& s, double now) {
        if (!keep) return;
        const long a0 = std::max(0L, s.nbuf - SR);
        keep(fs("attempt%02d_%05.1f-%05.1fs_rb-to-%.1fs.wav", rollbacks + 1, (double)a0 / SR, now, s.t), buf.data() + a0, buf.size() - (size_t)a0);
    }
    Cmd music_act(double onset, const std::string& rule, double now) {
        const std::string why = rule + fs(" at %.1fs", now); onset = std::max(onset, 0.0);
        if (mus_done) return music_left(onset, rule, now);
        if (!mus_anchor.has || now >= mus_anchor.v + MUS_INC_S) { mus_n = 0; mus_onset = onset; }
        if (mus_n >= 3 || mus_total >= MUS_TOTAL) {
            mus_done = true; events.push_back({now, why, fs("ACCEPTED: music left in after %d rollbacks", mus_total)});
            log(fs("  %6.1fs ", now) + why + fs(": accepted, music left in after %d rollbacks", mus_total));
            return music_left(onset, rule, now);
        }
        int ci = -1; for (size_t i = 0; i < snaps.size(); ++i) if (snaps[i].t <= mus_onset - MUS_DEPTHS[mus_n] + 1e-6) ci = (int)i;
        if (ci < 0) { if (snaps.empty()) return music_left(onset, rule, now); ci = 0; }
        const Snap s = snaps[ci]; const int n = mus_n + 1; const double first = mus_onset;
        keep_attempt(s, now);
        if (heal && mode == "live" && n == 3) {   // as restore(): the take leaves this watcher here
            ++mus_total;
            gave = true; gave_t = now; gave_why = fs("music from %.1fs survived %d rollbacks in the batch: healing at batch 1", first, n - 1);
            events.push_back({now, why, fs("HEAL: music, carried out at %.1fs for a batch-1 continuation", s.t)});
            const Snap hs = heal_point(s); log(fs("  %6.1fs HEAL (music): carried out at %.1fs", now, hs.t));
            cut(hs); ++reseeds;
            Cmd c; c.kind = Cmd::RESTORE; c.snap = hs; c.keep_rng = false; c.heal = true; return c;
        }
        cut(s);
        mus_n = n; mus_onset = first; ++mus_total;
        ++rollbacks; forced = true; mus_anchor = OptD(s.t); mus_redone_s += now - s.t;
        redone = s.redone + cur - s.step;
        immune_until = std::min(immune_until, s.t);
        if (anchor.has && anchor.v >= s.t - 1e-6) { anchor = OptD(); inc_n = 0; }   // that incident's audio is gone
        if (gave && s.t <= inc_onset + 1e-6) { gave = false; anchor = OptD(); inc_n = 0; }   // the audio that made another guard give up is being redrawn
        ++reseeds;
        events.push_back({now, why, fs("rolled back to %.1fs (music try %d, %.1f s before its first onset)", s.t, n, first - s.t)});
        log(fs("  %6.1fs ", now) + why + fs(": rolled back to %.1fs, %.1fs redone (music try %d, %.1f s before its first onset)", s.t, now - s.t, n, first - s.t));
        Cmd c; c.kind = Cmd::RESTORE; c.snap = s; c.keep_rng = false; return c;
    }

    // Where a heal leaves this watcher: never past an opening the lead guard left flagged (the continuation could not redraw an
    // opening it adopts). From the start snapshot instead, while it is held.
    Snap heal_point(const Snap& s) const { return (lead_bad && !snaps.empty() && snaps[0].step == 0) ? snaps[0] : s; }

    // ---- the shared rollback: escalation inside an incident, MAX_TRIES, the redo budget
    Cmd restore(double target, bool keep_rng, const std::string& why) {
        const double now = now_s();
        if (!keep_rng) {
            if (anchor.has && now < anchor.v + INC_S) { ++inc_n; target = inc_onset - BACK * std::pow(2.0, inc_n); }
            else { anchor = OptD(); inc_n = 0; inc_onset = target + BACK; }
        }
        int ci = -1; for (size_t i = 0; i < snaps.size(); ++i) if (snaps[i].t <= target + 1e-6) ci = (int)i;
        if (ci < 0) { if (snaps.empty()) return Cmd(); ci = 0; }
        const Snap s = snaps[ci]; const double key = round2(s.t); const int tr = ++tries[key];
        if (!keep_rng && inc_n >= MAX_TRIES) {
            immune_until = now; anchor = OptD(); events.push_back({now, why, fs("ACCEPTED after %d tries from %.1fs", MAX_TRIES, s.t)});
            log(fs("  %6.1fs ", now) + why + fs(": accepted (already %d tries from %.1fs)", MAX_TRIES, s.t));
            Issue i; i.t0 = round2(std::max(inc_onset, 0.0)); i.t1 = round2(now); i.rule = why; issues.push_back(i);
            if (heal && mode == "live") {   // continue from the deepest point tried, under a new watcher
                issues.pop_back(); gave = true; gave_t = now; gave_why = fs("incident from %.1fs survived %d retries in the batch: healing at batch 1", inc_onset, MAX_TRIES);
                events.push_back({now, why, fs("HEAL: carried out at %.1fs for a batch-1 continuation", s.t)});
                const Snap hs = heal_point(s); log(fs("  %6.1fs HEAL: carried out at %.1fs", now, hs.t));
                cut(hs); ++reseeds;
                Cmd c; c.kind = Cmd::RESTORE; c.snap = hs; c.keep_rng = false; c.heal = true; return c;
            }
            if (GIVE_UP) {
                gave = true; gave_t = now; gave_why = fs("incident from %.1fs survived %d retries (%g, %g, %g s back)", inc_onset, MAX_TRIES, BACK, 2 * BACK, 4 * BACK);
                events.push_back({now, why, "GAVE UP: re-roll this segment (" + gave_why + ")"}); log(fs("  %6.1fs GAVE UP: ", now) + gave_why);
            }
            return Cmd();
        }
        keep_attempt(s, now);
        cut(s);
        ++rollbacks; forced = true;
        redone = s.redone + cur - s.step;
        if (!keep_rng) {
            redone_s += now - s.t;
            if (GIVE_UP && redone_s > std::max(REDONE_MIN, REDONE_CAP * now)) {
                if (heal && mode == "live") {   // the redo budget heals too, as MAX_TRIES does
                    gave = true; gave_t = now; gave_why = fs("rollbacks redid %.1fs of %.1fs in the batch: healing at batch 1", redone_s, now);
                    events.push_back({now, why, fs("HEAL: redo budget spent, carried out at %.1fs for a batch-1 continuation", s.t)});
                    const Snap hs = heal_point(s); if (hs.id != s.id) cut(hs);
                    log(fs("  %6.1fs HEAL (redo budget): carried out at %.1fs", now, hs.t)); ++reseeds;
                    Cmd c; c.kind = Cmd::RESTORE; c.snap = hs; c.keep_rng = false; c.heal = true; return c;
                }
                gave = true; gave_t = now; gave_why = fs("rollbacks redid %.1fs of %.1fs", redone_s, now);
                events.push_back({now, why, "GAVE UP after this rollback: re-roll this segment (" + gave_why + ")"}); log(fs("  %6.1fs GAVE UP after this rollback: ", now) + gave_why);
            }
            anchor = OptD(s.t); ++reseeds;
        }
        events.push_back({now, why, fs("rolled back to %.1fs (try %d)", s.t, keep_rng ? tr : inc_n + 1)});
        log(fs("  %6.1fs ", now) + why + fs(": rolled back to %.1fs, %.1fs redone (try %d%s)", s.t, now - s.t, tr, keep_rng ? ", RNG restored" : ""));
        Cmd c; c.kind = Cmd::RESTORE; c.snap = s; c.keep_rng = keep_rng; return c;
    }

    // The settings a session log starts with, so that the reference watcher can be set up the same way (native/test_g3a.py).
    std::string session_header() const {
        std::string g; for (auto& x : guards) g += (g.empty() ? "" : ",") + x;
        return fs("H %llu %.17g %d %.17g %.17g ", seed, BACK, SAVE_EVERY, FLOOR1, FLOOR2) + (LEAD_LIMIT.has ? fs("%.17g", LEAD_LIMIT.v) : std::string("off")) + " " + mode + (heal ? "+heal" : "") + (split ? "+split" : "") + " " + (g.empty() ? "-" : g);
    }
    void init() {
        if (init_) return;
        hann2048_ = hanning(2048); hann4096_ = hanning(4096); fft2048_.init(2048); fft4096_.init(4096); init_ = true;
    }
};

// The guards over a FINISHED take (24 kHz mono), as vv_rollback.scan(): streamed in 0.133 s chunks through a dry-mode watcher,
// with every detection recorded.
inline std::vector<Issue> scan(const std::vector<float>& x, Watch& w, int chunk = 3200) {
    w.init(); w.mode = "dry"; w.gave = true; w.gave_t = 0.0; w.gave_why = "scan: record every detection";
    const long n = ((long)x.size() + chunk - 1) / chunk;
    for (long step = 0; step <= n; ++step) {
        if (w.tick(step).kind == Cmd::SAVE) w.push(step, (int)step);
        if (step < n) { const size_t a = (size_t)step * chunk, b = std::min(x.size(), a + chunk); w.append(&x[a], b - a); }
    }
    w.detect(false);   // the tail after the last scheduled check
    if (w.on("endcliff")) {   // the take's end (live: judged at the speech_end the model picks)
        Hit g = w.cliff_end_hit();
        if (g.ok) {
            bool dup = false; for (auto& i : w.issues) if (starts(i.rule, "end cliff") && std::fabs(i.t0 - round2(g.onset)) < 0.05) dup = true;
            if (!dup) { Issue i; i.t0 = round2(g.onset); i.t1 = round2(w.now_s()); i.rule = g.rule; w.issues.push_back(i); }
        }
    }
    return w.issues;
}

// The watcher of a heal continuation, from the first watcher right after its heal command (its buffer is then the kept audio) and
// that command's snapshot. As examples/serve.py sets it up, Watch(mode, seed + 101, inject=st), and as Watch.tick's inject branch
// leaves it at the heal call's step 1: the kept audio adopted, every scan starting at the join, the net step count carried.
// With nothing kept (the heal point was the take's start) it is a new watcher for a fresh take, from step 0.
inline void heal_adopt(Watch& hw, const Watch& first, const Snap& s) {
    hw.mode = first.mode; hw.seed = first.seed + 101ULL; hw.SAVE_EVERY = first.SAVE_EVERY; hw.BACK = first.BACK; hw.guards = first.guards;
    hw.set_limits(first.floor, first.lead); hw.FLOOR1 = first.FLOOR1; hw.FLOOR2 = first.FLOOR2; hw.LEAD_LIMIT = first.LEAD_LIMIT;
    hw.is_heal = true; hw.heal = false; hw.split = false; hw.force_at = -1; hw.healed_from = 0.0;
    hw.ast_fn = first.ast_fn; hw.AST_THR = first.AST_THR; hw.AST_WIN_S = first.AST_WIN_S; hw.AST_EVERY_S = first.AST_EVERY_S;
    const std::function<void(const std::string&)> lg = first.log; hw.log = [lg](const std::string& m) { lg(" [heal]" + m); };
    if (s.nbuf == 0) { hw.log("  heal from 0.0 s: nothing carried, starting the take fresh with a start snapshot"); return; }
    hw.buf.assign(first.buf.begin(), first.buf.begin() + s.nbuf);
    hw.redone = 1 - (s.step - s.redone); hw.healed_from = (double)s.nbuf / Watch::SR; hw.steps = 2; hw.cur = 1;
    const long nbuf = s.nbuf; const int hh = Watch::SR / Watch::F;
    hw.low_from = nbuf / hh;
    hw.click_from = std::max(0L, nbuf / (Watch::SR / 100) - (hw.CLICK_MAX + hw.CLICK_QUIET + 1));
    hw.drop_from = std::max(1L, nbuf / hw.DROP_H - hw.DROP_BACK - 1);
    hw.cliff_from = std::max(1L, nbuf / hw.CLIFF_H - hw.CLIFF_RUN - 1);
    hw.ast_from = nbuf;
    hw.mus_from = std::max(0L, fdiv(nbuf - hw.MUS_N, hw.MUS_HOP) - (long)(hw.MUS_HOLD * Watch::SR / hw.MUS_HOP));
    if (nbuf >= (long)(hw.SPEECH_S * Watch::SR)) hw.speech_done = true;   // the first watcher passed this opening
}

// The report of a healed take, merged as examples/serve.py merges it: the heal watcher's report; issues = the first watcher's
// before the join, then the heal watcher's; status from those; join_s, the first watcher's own report ("batch"), heal_s.
inline std::string merged_report(Watch& first, Watch& hw, double join, double heal_s) {
    const std::string b = first.report_json(); hw.report_json();   // (each adds its own lead-in latch issue, as report() does)
    std::vector<Issue> is; for (auto& i : first.issues) if (i.t0 < join) is.push_back(i);
    is.insert(is.end(), hw.issues.begin(), hw.issues.end());
    return hw.report_json(&is, fs(", \"join_s\": %.17g, \"batch\": ", round2(join)) + b + fs(", \"heal_s\": %.1f", heal_s));
}

// A simulated engine for the decision test: the "model" reads its audio from a file, one 0.133 s chunk per step. While fewer than
// cure_after fresh streams have been drawn it reads `bad`, afterwards `good` (the same length), so a defect can persist through
// any number of retries or be cured by one (without a heal, fresh streams = rollbacks; a heal draws one too). At the end of the
// file the model "picks speech_end": end_cliff() may hold the take one more chunk (of silence). Every append, every tick's answer
// and every end_cliff answer goes to the session log, in the engine's own format. A heal command is carried out as the engine
// carries it out: the watcher is replaced (heal_adopt) and the steps are numbered as the heal call's. Returns the final report.
inline std::string simulate(Watch& w0, const std::vector<float>& bad, const std::vector<float>& good, int cure_after, FILE* txt, FILE* f32) {
    w0.init(); fprintf(txt, "%s\n", w0.session_header().c_str());
    const int chunk = 3200; const long cap = 8 * ((long)bad.size() / chunk + 8); std::vector<float> zeros(chunk, 0.f);
    Watch hw; Watch* w = &w0; bool healed = false; double join = 0.0;
    for (long step = 0; step < cap; ++step) {
        const Cmd c = w->tick(step);
        fprintf(txt, "T %ld %d %ld %d %llu\n", step, c.heal ? 4 : (int)c.kind, c.kind == Cmd::RESTORE ? c.snap.step : -1L, c.keep_rng ? 1 : 0, c.kind == Cmd::RESTORE && !c.keep_rng ? w->fresh_seed() : 0ULL);
        if (c.kind == Cmd::SAVE) w->push(step, (int)step);
        else if (c.kind == Cmd::STOP) break;
        if (c.heal) {
            if (healed) throw std::runtime_error("vv_guard: a heal's watcher asked for a heal");
            heal_adopt(hw, w0, c.snap); hw.init(); healed = true; w = &hw; join = (double)c.snap.nbuf / Watch::SR;
            // J: kept samples, net steps, and the stream the take goes on with (0 = kept): the first watcher's fresh draw, or the heal's own seed for a fresh take
            fprintf(txt, "J %ld %ld %llu\n%s\n", c.snap.nbuf, c.snap.step - c.snap.redone, c.keep_rng ? 0ULL : (c.snap.nbuf == 0 ? hw.seed : w0.fresh_seed()), hw.session_header().c_str());
            if (c.snap.nbuf == 0) { step = -1; continue; }   // a fresh take: its own step 0 is next
            step = 1;                                        // the heal call's step 1 runs from the adopted state
        }
        const size_t pos = w->buf.size(); const float* src;
        if (pos + chunk > bad.size()) {   // the take's end
            const bool hold = !w->buf.empty() && w->end_cliff(); fprintf(txt, "E %ld %d\n", step, hold ? 1 : 0);
            if (!hold) break;
            src = zeros.data();
        } else src = (w0.reseeds + hw.reseeds >= cure_after ? good : bad).data() + pos;
        w->append(src, chunk); fwrite(src, 4, chunk, f32); fprintf(txt, "A %ld %d\n", step, chunk);
    }
    const std::string rep = healed ? merged_report(w0, hw, join, 0.0) : w0.report_json();
    fprintf(txt, "R %s\n", rep.c_str());
    return rep;
}

}  // namespace vvg
