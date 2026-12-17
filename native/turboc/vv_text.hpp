// SPDX-License-Identifier: MIT
// vv_text.hpp: the text side of VibeVoice in C++, with no dependencies: the Qwen2 byte-level BPE tokenizer (read from the
// checkpoint's vocab.json, merges.txt and tokenizer_config.json) and the VibeVoice processor's prompt layout.
// It reproduces transformers' Qwen2 tokenizer for text that is already in Unicode NFC; other text is refused
// (is_nfc_safe), since NFC normalisation would need the full composition tables.
#pragma once
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vvt {
#include "vv_unicode.inc"

inline bool in_ranges(const uint32_t (*r)[2], size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t m = (lo + hi) / 2; if (c > r[m][1]) lo = m + 1; else hi = m; }
    return lo < n && c >= r[lo][0];
}
inline bool is_L(uint32_t c) { return in_ranges(VV_L, VV_L_N, c); }
inline bool is_N(uint32_t c) { return in_ranges(VV_N, VV_N_N, c); }
inline bool is_S(uint32_t c) { return in_ranges(VV_WS, VV_WS_N, c); }
inline bool is_nl(uint32_t c) { return c == '\r' || c == '\n'; }

inline std::vector<uint32_t> utf8_decode(const std::string& s) {
    std::vector<uint32_t> out; size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = s[i]; uint32_t cp; int k;
        if (c < 0x80) { cp = c; k = 1; } else if ((c >> 5) == 6) { cp = c & 0x1F; k = 2; } else if ((c >> 4) == 14) { cp = c & 0x0F; k = 3; }
        else if ((c >> 3) == 30) { cp = c & 0x07; k = 4; } else throw std::runtime_error("vv_text: invalid UTF-8");
        if (i + k > n) throw std::runtime_error("vv_text: truncated UTF-8");
        for (int j = 1; j < k; ++j) { unsigned char d = s[i + j]; if ((d >> 6) != 2) throw std::runtime_error("vv_text: invalid UTF-8"); cp = (cp << 6) | (d & 0x3F); }
        // the shortest form only, no surrogates, nothing above U+10FFFF
        if ((k == 2 && cp < 0x80) || (k == 3 && cp < 0x800) || (k == 4 && cp < 0x10000) || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) throw std::runtime_error("vv_text: invalid UTF-8");
        out.push_back(cp); i += k;
    }
    return out;
}
inline void utf8_append(std::string& s, uint32_t c) {
    if (c < 0x80) s += (char)c;
    else if (c < 0x800) { s += (char)(0xC0 | (c >> 6)); s += (char)(0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { s += (char)(0xE0 | (c >> 12)); s += (char)(0x80 | ((c >> 6) & 0x3F)); s += (char)(0x80 | (c & 0x3F)); }
    else { s += (char)(0xF0 | (c >> 18)); s += (char)(0x80 | ((c >> 12) & 0x3F)); s += (char)(0x80 | ((c >> 6) & 0x3F)); s += (char)(0x80 | (c & 0x3F)); }
}
inline bool is_nfc_safe(const std::vector<uint32_t>& cps) {
    for (uint32_t c : cps) if (in_ranges(VV_NOT_NFC, VV_NOT_NFC_N, c)) return false;
    return true;
}

// ---- a minimal JSON reader (objects, arrays, strings, numbers, true/false/null) ----
struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    double num = 0; bool b = false; std::string str; std::vector<Json> arr; std::vector<std::pair<std::string, Json>> obj;
    const Json* get(const std::string& k) const { for (auto& kv : obj) if (kv.first == k) return &kv.second; return nullptr; }
};
struct JsonParser {
    const std::string& s; size_t i = 0; int depth = 0;
    explicit JsonParser(const std::string& t) : s(t) {}
    // The whole text as one value: nothing but white space may follow it.
    Json document() { Json j = value(); ws(); if (i != s.size()) fail("text after the value"); return j; }
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i; }
    [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("vv_text: JSON: ") + m + " at byte " + std::to_string(i)); }
    uint32_t hex4() { if (i + 4 > s.size()) fail("short \\u"); uint32_t v = 0; for (int k = 0; k < 4; ++k) { char c = s[i++]; v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10; else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else fail("bad \\u"); } return v; }
    std::string string() {
        if (s[i] != '"') fail("expected string"); ++i; std::string out;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c != '\\') { out += c; continue; }
            if (i >= s.size()) fail("bad escape"); char e = s[i++];
            switch (e) {
                case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break; case 'b': out += '\b'; break; case 'f': out += '\f'; break;
                case 'u': { uint32_t cp = hex4();
                    if (cp >= 0xDC00 && cp <= 0xDFFF) fail("lone surrogate");
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (!(i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u')) fail("lone surrogate");
                        i += 2; uint32_t lo = hex4(); if (lo < 0xDC00 || lo > 0xDFFF) fail("lone surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); }
                    utf8_append(out, cp); break; }
                case '"': case '\\': case '/': out += e; break;
                default: fail("bad escape");
            }
        }
        if (i >= s.size()) fail("unterminated string"); ++i; return out;
    }
    Json value() {
        ws(); if (i >= s.size()) fail("unexpected end"); Json j; char c = s[i];
        struct Depth { int& d; explicit Depth(int& x) : d(x) { ++d; } ~Depth() { --d; } } guard(depth);
        if (depth > 128) fail("nested too deep");
        if (c == '{') { j.kind = Json::Obj; ++i; ws(); if (i < s.size() && s[i] == '}') { ++i; return j; }
            for (;;) { ws(); if (i >= s.size()) fail("unexpected end"); std::string k = string(); ws(); if (i >= s.size() || s[i] != ':') fail("expected ':'"); ++i; j.obj.emplace_back(std::move(k), value()); ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; } if (i < s.size() && s[i] == '}') { ++i; return j; } fail("expected ',' or '}'"); } }
        if (c == '[') { j.kind = Json::Arr; ++i; ws(); if (i < s.size() && s[i] == ']') { ++i; return j; }
            for (;;) { j.arr.push_back(value()); ws(); if (i < s.size() && s[i] == ',') { ++i; continue; } if (i < s.size() && s[i] == ']') { ++i; return j; } fail("expected ',' or ']'"); } }
        if (c == '"') { j.kind = Json::Str; j.str = string(); return j; }
        if (s.compare(i, 4, "true") == 0) { i += 4; j.kind = Json::Bool; j.b = true; return j; }
        if (s.compare(i, 5, "false") == 0) { i += 5; j.kind = Json::Bool; return j; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return j; }
        size_t e = i; while (e < s.size() && (s[e] == '-' || s[e] == '+' || s[e] == '.' || s[e] == 'e' || s[e] == 'E' || (s[e] >= '0' && s[e] <= '9'))) ++e;
        if (e == i) fail("unexpected character"); j.kind = Json::Num;
        try { size_t used = 0; const std::string t = s.substr(i, e - i); j.num = std::stod(t, &used); if (used != t.size()) fail("bad number"); } catch (const std::logic_error&) { fail("bad number"); }
        i = e; return j;
    }
};
inline std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) throw std::runtime_error("vv_text: cannot open " + path);
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

// ---- the tokenizer ----
struct PairHash { size_t operator()(const std::pair<int, int>& p) const { return ((size_t)(uint32_t)p.first << 32) ^ (uint32_t)p.second; } };

class Tokenizer {
public:
    int speech_start = -1, speech_end = -1, speech_diffusion = -1, eos = -1;

    // dir holds vocab.json, merges.txt and tokenizer_config.json (the Qwen2.5 tokenizer files VibeVoice uses).
    void load(const std::string& dir) {
        { std::string t = slurp(dir + "/vocab.json"); JsonParser p(t); Json j = p.value();
          for (auto& kv : j.obj) { int id = (int)kv.second.num; vocab_[kv.first] = id; if (id >= (int)id2tok_.size()) id2tok_.resize(id + 1); id2tok_[id] = kv.first; } }
        { std::ifstream f(dir + "/merges.txt"); if (!f) throw std::runtime_error("vv_text: cannot open merges.txt"); std::string line; int rank = 0;
          while (std::getline(f, line)) {
              if (!line.empty() && line.back() == '\r') line.pop_back();
              if (line.empty() || line.rfind("#version", 0) == 0) continue;
              size_t sp = line.find(' '); if (sp == std::string::npos) continue;
              auto a = vocab_.find(line.substr(0, sp)), b = vocab_.find(line.substr(sp + 1)), ab = vocab_.find(line.substr(0, sp) + line.substr(sp + 1));
              if (a == vocab_.end() || b == vocab_.end() || ab == vocab_.end()) { ++rank; continue; }
              merges_[{a->second, b->second}] = {rank++, ab->second};
          } }
        { std::string t = slurp(dir + "/tokenizer_config.json"); JsonParser p(t); Json j = p.value(); const Json* a = j.get("added_tokens_decoder");
          if (a) for (auto& kv : a->obj) { const Json* c = kv.second.get("content"); if (c) added_.emplace_back(c->str, std::stoi(kv.first)); } }
        for (int b = 0; b < 256; ++b) {   // GPT-2's bytes_to_unicode: printable bytes map to themselves, the rest to U+0100 + n
            bool keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            std::string s; utf8_append(s, keep ? (uint32_t)b : 0u); byte_tok_[b] = -1; (void)s;
        }
        { int n = 0; for (int b = 0; b < 256; ++b) { bool keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
              std::string s; utf8_append(s, keep ? (uint32_t)b : (uint32_t)(256 + n++)); auto it = vocab_.find(s);
              if (it == vocab_.end()) throw std::runtime_error("vv_text: a byte has no token in the vocabulary"); byte_tok_[b] = it->second; } }
        auto id = [&](const char* s) { for (auto& a : added_) if (a.first == s) return a.second; return -1; };
        speech_start = id("<|vision_start|>"); speech_end = id("<|vision_end|>"); speech_diffusion = id("<|vision_pad|>"); eos = id("<|endoftext|>");
        if (speech_start < 0 || speech_end < 0 || speech_diffusion < 0) throw std::runtime_error("vv_text: the speech tokens are missing from tokenizer_config.json");
    }

    // Token ids of text (UTF-8, must be NFC-safe). Added tokens written out in the text become their ids.
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out; size_t pos = 0;
        while (pos < text.size()) {
            size_t best = std::string::npos; const std::pair<std::string, int>* which = nullptr;
            for (auto& a : added_) { size_t p = text.find(a.first, pos); if (p < best) { best = p; which = &a; } }
            encode_plain(text.substr(pos, best == std::string::npos ? std::string::npos : best - pos), out);
            if (!which) break;
            out.push_back(which->second); pos = best + which->first.size();
        }
        return out;
    }

private:
    std::unordered_map<std::string, int> vocab_; std::vector<std::string> id2tok_;
    std::unordered_map<std::pair<int, int>, std::pair<int, int>, PairHash> merges_;   // (a, b) -> (rank, merged id)
    std::vector<std::pair<std::string, int>> added_; int byte_tok_[256];
    mutable std::unordered_map<std::string, std::vector<int>> cache_;

    void bpe(const std::string& piece, std::vector<int>& out) const {
        auto hit = cache_.find(piece);
        if (hit != cache_.end()) { out.insert(out.end(), hit->second.begin(), hit->second.end()); return; }
        std::vector<int> t; t.reserve(piece.size());
        for (unsigned char b : piece) t.push_back(byte_tok_[b]);
        for (;;) {
            int best = INT32_MAX, at = -1, merged = -1;
            for (size_t i = 0; i + 1 < t.size(); ++i) { auto it = merges_.find({t[i], t[i + 1]}); if (it != merges_.end() && it->second.first < best) { best = it->second.first; at = (int)i; merged = it->second.second; } }
            if (at < 0) break;
            const int a = t[at], b = t[at + 1]; std::vector<int> n; n.reserve(t.size());
            for (size_t i = 0; i < t.size(); ++i) { if (i + 1 < t.size() && t[i] == a && t[i + 1] == b) { n.push_back(merged); ++i; } else n.push_back(t[i]); }
            t.swap(n);
        }
        cache_[piece] = t; out.insert(out.end(), t.begin(), t.end());
    }

    // The pre-tokenizer's pattern, alternatives tried in order at each position (leftmost match, greedy, with backtracking):
    // (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    static size_t match(const std::vector<uint32_t>& c, size_t i) {
        const size_t n = c.size(); auto low = [](uint32_t x) { return (x >= 'A' && x <= 'Z') ? x + 32 : x; };
        if (c[i] == '\'' && i + 1 < n) {
            uint32_t a = low(c[i + 1]), b = i + 2 < n ? low(c[i + 2]) : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        }
        { size_t j = i; if (!is_nl(c[j]) && !is_L(c[j]) && !is_N(c[j]) && j + 1 < n && is_L(c[j + 1])) ++j;
          if (is_L(c[j])) { while (j < n && is_L(c[j])) ++j; return j; } }
        if (is_N(c[i])) return i + 1;
        { auto other = [&](size_t k) { return k < n && !is_S(c[k]) && !is_L(c[k]) && !is_N(c[k]); };
          size_t j = i; if (c[j] == ' ' && other(j + 1)) ++j;
          if (other(j)) { while (other(j)) ++j; while (j < n && is_nl(c[j])) ++j; return j; } }
        if (is_S(c[i])) {
            size_t e = i; while (e < n && is_S(c[e])) ++e;                       // the whitespace run [i, e)
            size_t last = e; while (last > i && !is_nl(c[last - 1])) --last;     // one past the run's last newline, or i
            if (last > i) return last;                                           // \s*[\r\n]+
            if (e == n) return e;                                                // \s+(?!\S) at the end of the text
            if (e - i >= 2) return e - 1;                                        // \s+(?!\S): leave one for what follows
            return e;                                                            // \s+
        }
        return i + 1;
    }
    void encode_plain(const std::string& text, std::vector<int>& out) const {
        if (text.empty()) return;
        std::vector<uint32_t> c = utf8_decode(text);
        if (!is_nfc_safe(c)) throw std::runtime_error("vv_text: the text may not be in Unicode NFC (it has combining or decomposable characters); normalise it to NFC first");
        size_t i = 0; std::string piece;
        while (i < c.size()) { size_t e = match(c, i); piece.clear(); for (size_t k = i; k < e; ++k) utf8_append(piece, c[k]); bpe(piece, out); i = e; }
    }
};

// ---- the processor's prompt (VibeVoiceProcessor._process_single) ----
struct Line { long long speaker; std::string text; };
struct Prompt { std::vector<int> ids; std::vector<char> speech_mask; std::vector<Line> lines; int n_speakers = 0; };

// Python's str.isspace(), which str.strip() and the regular expression's \s use for text.
inline bool py_space(uint32_t c) { return in_ranges(VV_PYSPACE, VV_PYSPACE_N, c); }
// A decimal digit as Python's \d and int() read it (any script's digits): its value, or -1.
inline int py_digit(uint32_t c) {
    size_t lo = 0, hi = VV_PYDIGIT0_N;
    while (lo < hi) { size_t m = (lo + hi) / 2; if (c > VV_PYDIGIT0[m] + 9) lo = m + 1; else hi = m; }
    return lo < VV_PYDIGIT0_N && c >= VV_PYDIGIT0[lo] ? (int)(c - VV_PYDIGIT0[lo]) : -1;
}
inline std::vector<uint32_t> strip(const std::vector<uint32_t>& c, size_t a, size_t b) {
    while (a < b && py_space(c[a])) ++a; while (b > a && py_space(c[b - 1])) --b; return std::vector<uint32_t>(c.begin() + a, c.begin() + b);
}
inline std::string to_utf8(const std::vector<uint32_t>& c) { std::string s; for (uint32_t x : c) utf8_append(s, x); return s; }
// The script's lines as VibeVoiceProcessor._parse_script reads them: script.strip().split("\n"), each line stripped and
// matched against ^Speaker\s+(\d+)\s*:\s*(.*)$ ignoring case; the text is " " + the rest, stripped. A line that does not
// match is skipped, as there (it logs a warning). Ids are shifted to start at 0 when the smallest is above 0.
inline std::vector<Line> parse_script(const std::string& script) {
    const std::vector<uint32_t> all = utf8_decode(script); const std::vector<uint32_t> c = strip(all, 0, all.size());
    std::vector<Line> out; long long mn = INT64_MAX;
    // ignoring case as Python's re does for text: the long s (U+017F) is an s, the Kelvin sign (U+212A) a k
    auto fold = [](uint32_t x) -> uint32_t { if (x >= 'A' && x <= 'Z') return x + 32; if (x == 0x17F) return 's'; if (x == 0x212A) return 'k'; return x; };
    static const char* WORD = "speaker";
    for (size_t a = 0; a <= c.size();) {
        size_t b = a; while (b < c.size() && c[b] != '\n') ++b;
        const std::vector<uint32_t> l = strip(c, a, b); a = b + 1;
        if (l.size() < 8) continue;
        bool ok = true; for (int k = 0; k < 7; ++k) ok = ok && fold(l[k]) == (uint32_t)WORD[k];
        if (!ok) continue;
        size_t i = 7, s0 = i; while (i < l.size() && py_space(l[i])) ++i; if (i == s0) continue;
        size_t d0 = i; long long id = 0; while (i < l.size() && py_digit(l[i]) >= 0) { if (i - d0 < 18) id = id * 10 + py_digit(l[i]); ++i; }
        if (i == d0) continue;
        const bool too_long = i - d0 > 18;
        while (i < l.size() && py_space(l[i])) ++i; if (i >= l.size() || l[i] != ':') continue; ++i;
        if (too_long) throw std::runtime_error("vv_text: a speaker number in the script is too long");   // only once the line is known to be a speaker line
        out.push_back({id, " " + to_utf8(strip(l, i, l.size()))}); if (id < mn) mn = id;
    }
    if (out.empty()) throw std::runtime_error("vv_text: no 'Speaker N: text' lines in the script");
    if (mn > 0) for (auto& x : out) x.speaker -= 1;
    return out;
}
// voice_frames[i] = latent frames of speaker i's voice clip (ceil(samples / 3200)). The mask marks the voice positions.
inline Prompt build_prompt(const Tokenizer& tk, const std::string& script, const std::vector<int>& voice_frames) {
    Prompt p; p.lines = parse_script(script);
    auto add = [&](const std::vector<int>& t, bool m) { p.ids.insert(p.ids.end(), t.begin(), t.end()); p.speech_mask.insert(p.speech_mask.end(), t.size(), m ? 1 : 0); };
    add(tk.encode(" Transform the text provided by various speakers into speech output, utilizing the distinct voice of each respective speaker.\n"), false);
    std::vector<long long> seen; for (auto& l : p.lines) { bool f = false; for (long long s : seen) f |= s == l.speaker; if (!f) seen.push_back(l.speaker); }
    p.n_speakers = (int)seen.size();
    const size_t nv = voice_frames.size() < seen.size() ? voice_frames.size() : seen.size();   // voice_samples[:len(all_speakers)]
    if (nv) {
        add(tk.encode(" Voice input:\n"), false);
        for (size_t i = 0; i < nv; ++i) {
            add(tk.encode(" Speaker " + std::to_string(i) + ":"), false); add({tk.speech_start}, false);
            add(std::vector<int>(voice_frames[i], tk.speech_diffusion), true); add({tk.speech_end}, false); add(tk.encode("\n"), false);
        }
    }
    add(tk.encode(" Text input:\n"), false);
    for (auto& l : p.lines) add(tk.encode(" Speaker " + std::to_string(l.speaker) + ":" + l.text + "\n"), false);
    add(tk.encode(" Speech output:\n"), false); add({tk.speech_start}, false);
    return p;
}
}  // namespace vvt
