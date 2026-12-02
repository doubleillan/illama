#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace illama::cache {

inline uint64_t available_ram() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (uint64_t) st.ullAvailPhys;
#endif
    size_t free_b = 0, total_b = 0;
    if (auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        ggml_backend_dev_memory(cpu, &free_b, &total_b);
        return (uint64_t) free_b;
    }
    return 0;
}

inline void admit_ram(uint64_t need, uint64_t floor) {
    if (floor == 0 && need == 0) return;
    const uint64_t avail = available_ram();
    if (avail == 0) return;
    if (avail < floor || avail - floor < need) {
        throw std::runtime_error("RAM floor exceeded; previous image retained");
    }
}

inline ggml_backend_dev_t gpu_device(int index = 0) {
    const size_t n = ggml_backend_dev_count();
    int seen = 0;
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            if (seen == index) return dev;
            ++seen;
        }
    }
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
}

struct DeviceImage {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * storage = nullptr;
    std::vector<size_t> offsets;
    std::vector<size_t> lengths;
    uint64_t bytes = 0;

    DeviceImage() = default;
    DeviceImage(const DeviceImage &) = delete;
    DeviceImage & operator=(const DeviceImage &) = delete;
    ~DeviceImage() { clear(); }

    void clear() {
        if (buffer) { ggml_backend_buffer_free(buffer); buffer = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        storage = nullptr;
        offsets.clear();
        lengths.clear();
        bytes = 0;
    }

    bool allocate(const std::vector<size_t> & sizes, ggml_backend_dev_t dev) {
        clear();
        if (!dev) return false;
        uint64_t total = 0;
        offsets.reserve(sizes.size());
        lengths = sizes;
        for (size_t s : sizes) {
            offsets.push_back((size_t) total);
            if (s > UINT64_MAX - total) return false;
            total += s;
        }
        if (total == 0) { bytes = 0; return true; }
        size_t free_b = 0, tot_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &tot_b);
        if (tot_b > 0 && (uint64_t) free_b < total + (256ull << 20)) return false;

        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * 4;
        params.no_alloc = true;
        ctx = ggml_init(params);
        if (!ctx) return false;
        storage = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) total);
        if (!storage) { clear(); return false; }
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        if (!buft) { clear(); return false; }
        buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buffer) { clear(); return false; }
        bytes = total;
        return true;
    }

    template <class Fn>
    void upload(Fn && reader, uint64_t floor) {
        if (bytes == 0 || !storage) return;
        constexpr size_t kChunk = 4u << 20;
        std::vector<uint8_t> buf(std::min<size_t>(kChunk, (size_t) bytes));
        for (size_t i = 0; i < lengths.size(); ++i) {
            const size_t len = lengths[i];
            for (size_t at = 0; at < len;) {
                const size_t n = std::min(buf.size(), len - at);
                if (floor) admit_ram(0, floor);
                if (!reader(i, at, buf.data(), n)) throw std::runtime_error("VRAM cache upload failed");
                ggml_backend_tensor_set(storage, buf.data(), offsets[i] + at, n);
                at += n;
            }
        }
    }

    template <class Fn>
    void download(Fn && writer, uint64_t floor) const {
        if (bytes == 0 || !storage) return;
        constexpr size_t kChunk = 4u << 20;
        std::vector<uint8_t> buf(std::min<size_t>(kChunk, (size_t) bytes));
        for (size_t i = 0; i < lengths.size(); ++i) {
            const size_t len = lengths[i];
            for (size_t at = 0; at < len;) {
                const size_t n = std::min(buf.size(), len - at);
                if (floor) admit_ram(0, floor);
                ggml_backend_tensor_get(storage, buf.data(), offsets[i] + at, n);
                if (!writer(i, at, buf.data(), n)) throw std::runtime_error("VRAM cache download failed");
                at += n;
            }
        }
    }
};

} // namespace illama::cache
