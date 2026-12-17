// SPDX-License-Identifier: MIT
// vv_safetensors.hpp: read-only access to a checkpoint directory of .safetensors shards, memory-mapped, no dependencies.
// A tensor is a name, a dtype string ("BF16", "F32", ...), a shape and a pointer to its bytes in the mapped file.
#pragma once
#include "vv_text.hpp"   // the small JSON reader
#include <algorithm>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vvt {
struct Tensor { std::string dtype; std::vector<int64_t> shape; const uint8_t* data = nullptr; size_t nbytes = 0;
    int64_t numel() const { int64_t n = 1; for (auto d : shape) n *= d; return n; } };

class Checkpoint {
public:
    Checkpoint() = default; Checkpoint(const Checkpoint&) = delete; Checkpoint& operator=(const Checkpoint&) = delete;
    ~Checkpoint() { for (auto& m : maps_) { munmap(m.first, m.second); } }

    // Map every *.safetensors file in dir (a model snapshot directory).
    void open(const std::string& dir) {
        std::vector<std::string> files; DIR* d = opendir(dir.c_str()); if (!d) throw std::runtime_error("vv_safetensors: cannot open directory " + dir);
        while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(dir + "/" + n); }
        closedir(d); std::sort(files.begin(), files.end());
        if (files.empty()) throw std::runtime_error("vv_safetensors: no .safetensors file in " + dir);
        for (auto& f : files) map_file(f);
    }
    const Tensor& get(const std::string& name) const { auto it = t_.find(name); if (it == t_.end()) throw std::runtime_error("vv_safetensors: no tensor named " + name); return it->second; }
    bool has(const std::string& name) const { return t_.count(name) != 0; }
    const std::map<std::string, Tensor>& all() const { return t_; }

private:
    std::map<std::string, Tensor> t_; std::vector<std::pair<void*, size_t>> maps_;
    void map_file(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY); if (fd < 0) throw std::runtime_error("vv_safetensors: cannot open " + path);
        struct stat sb; if (fstat(fd, &sb) != 0) { close(fd); throw std::runtime_error("vv_safetensors: cannot stat " + path); }
        void* m = mmap(nullptr, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
        if (m == MAP_FAILED) throw std::runtime_error("vv_safetensors: cannot map " + path);
        maps_.emplace_back(m, sb.st_size); const uint8_t* base = (const uint8_t*)m;
        if (sb.st_size < 8) throw std::runtime_error("vv_safetensors: file too short: " + path);
        uint64_t hlen; memcpy(&hlen, base, 8);
        if (8 + hlen > (uint64_t)sb.st_size) throw std::runtime_error("vv_safetensors: bad header length in " + path);
        std::string header((const char*)base + 8, hlen); JsonParser p(header); Json j = p.value(); const uint8_t* data = base + 8 + hlen; const size_t dlen = sb.st_size - 8 - hlen;
        for (auto& kv : j.obj) {
            if (kv.first == "__metadata__") continue;
            const Json *dt = kv.second.get("dtype"), *sh = kv.second.get("shape"), *off = kv.second.get("data_offsets");
            if (!dt || !sh || !off || off->arr.size() != 2) throw std::runtime_error("vv_safetensors: bad entry for " + kv.first);
            Tensor t; t.dtype = dt->str; for (auto& d : sh->arr) t.shape.push_back((int64_t)d.num);
            const size_t b = (size_t)off->arr[0].num, e = (size_t)off->arr[1].num;
            if (e < b || e > dlen) throw std::runtime_error("vv_safetensors: offsets out of range for " + kv.first);
            t.data = data + b; t.nbytes = e - b;
            const int64_t bpe = t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "I16" ? 2 : t.dtype == "F32" || t.dtype == "I32" ? 4 : t.dtype == "F64" || t.dtype == "I64" ? 8 : t.dtype == "U8" || t.dtype == "I8" || t.dtype == "BOOL" ? 1 : 0;
            if (bpe == 0 || (size_t)(t.numel() * bpe) != t.nbytes) throw std::runtime_error("vv_safetensors: size does not match shape and dtype for " + kv.first);
            if (t_.count(kv.first)) throw std::runtime_error("vv_safetensors: tensor in two files: " + kv.first);
            t_[kv.first] = std::move(t);
        }
    }
};
// Two order-sensitive checksums over a tensor's bytes as little-endian 64-bit words (the tail zero-padded): the sum of the
// words, and the sum of word * (index + 1), both modulo 2^64. Cheap to compute the same way in numpy.
inline std::pair<uint64_t, uint64_t> checksum(const uint8_t* p, size_t n) {
    uint64_t a = 0, b = 0, i = 0; size_t k = 0;
    for (; k + 8 <= n; k += 8) { uint64_t w; memcpy(&w, p + k, 8); a += w; b += w * (++i); }
    if (k < n) { uint64_t w = 0; memcpy(&w, p + k, n - k); a += w; b += w * (++i); }
    return {a, b};
}
}  // namespace vvt
