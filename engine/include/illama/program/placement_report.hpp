#pragma once
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace illama::placement {
struct Row {
    std::string kind = "layers", part = "weights", device, path;
    int layer = -1;
    int64_t gpu = -1, ram = -1, file = -1;
    std::vector<int> gpu_experts, ram_experts, file_experts;
    std::vector<uint32_t> recent_freq;
};
inline std::string quote(const std::string & value) {
    std::ostringstream s; s << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') s << '\\' << c;
        else if (c < 32) { char b[7]; std::snprintf(b, sizeof b, "\\u%04x", c); s << b; }
        else s << c;
    }
    s << '"'; return s.str();
}
inline std::string encode(const std::vector<Row> & rows, const char * engine) {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    std::ostringstream s;
    s << "{\"schema\":\"illama.placement.v1\",\"engine\":" << quote(engine)
      << ",\"sampled_ms\":" << ms << ",\"boundary\":\"quiescent\",\"rows\":[";
    bool first = true;
    for (const auto & r : rows) {
        if (!first) s << ','; first = false;
        s << "{\"kind\":" << quote(r.kind) << ",\"part\":" << quote(r.part)
          << ",\"layer\":" << r.layer << ",\"device\":" << quote(r.device)
          << ",\"path\":" << quote(r.path);
        for (const auto & p : {std::pair<const char *, int64_t>{"gpu_bytes", r.gpu},
                             {"ram_allocated_bytes", r.ram}, {"file_bytes", r.file}}) {
            s << ",\"" << p.first << "\":";
            if (p.second < 0) s << "null"; else s << p.second;
        }
        auto ids = [&](const char * key, const std::vector<int> & values) {
            s << ",\"" << key << "\":[";
            for (size_t i = 0; i < values.size(); ++i) { if (i) s << ','; s << values[i]; }
            s << ']';
        };
        if (r.part == "experts") {
            ids("gpu_experts", r.gpu_experts); ids("ram_experts", r.ram_experts); ids("file_experts", r.file_experts);
            if (!r.recent_freq.empty()) {
                s << ",\"recent_freq\":[";
                for (size_t i = 0; i < r.recent_freq.size(); ++i) { if (i) s << ','; s << r.recent_freq[i]; }
                s << ']';
            }
        }
        s << '}';
    }
    s << "]}"; return s.str();
}
inline void emit(const std::vector<Row> & rows, const char * engine) noexcept {
    try {
        const auto value = "ILLAMA_PLACEMENT " + encode(rows, engine) + "\n";
        std::fwrite(value.data(), 1, value.size(), stderr);
        std::fflush(stderr);
    } catch (...) {}
}
} // namespace illama::placement
