#pragma once
#include "illama_net.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <random>
#ifdef _WIN32
#include <windows.h>
#endif

namespace illama::net {

class SharedMemoryWire {
    static constexpr size_t chunk_bytes = 1ull << 20;
    static constexpr size_t slots = 2;
    static constexpr uint64_t magic = 0x314d4853414d4c49ull;
#ifdef _WIN32
    struct alignas(64) Header {
        uint64_t signature;
        uint64_t size;
        alignas(64) volatile LONG64 ready[2][slots];
    };
    HANDLE mapping_ = nullptr;
    HANDLE free_[2] { nullptr, nullptr };
    Header * view_ = nullptr;
    unsigned lane_ = 0;
    uint64_t sent_ = 0, received_ = 0;
    static constexpr size_t mapping_bytes = sizeof(Header) + 2 * slots * chunk_bytes;
    uint8_t * slot(unsigned lane, size_t index) {
        return (uint8_t *) view_ + sizeof(Header) + (lane * slots + index) * chunk_bytes;
    }
    static LONG64 load(volatile LONG64 * value) { return InterlockedCompareExchange64(value, 0, 0); }
#endif
    std::string name_;
    bool creator_ = false;
    std::atomic<bool> interrupted_ { false };
    std::atomic<uint64_t> sent_bytes_ { 0 }, received_bytes_ { 0 };
    explicit SharedMemoryWire(bool creator) : creator_(creator) {}
public:
    ~SharedMemoryWire() {
        interrupt();
#ifdef _WIN32
        if (view_) UnmapViewOfFile(view_);
        for (auto handle : free_) if (handle) CloseHandle(handle);
        if (mapping_) CloseHandle(mapping_);
#endif
    }
    SharedMemoryWire(const SharedMemoryWire &) = delete;
    const std::string & name() const { return name_; }
    bool creator() const { return creator_; }
    std::pair<uint64_t, uint64_t> counts() const { return { sent_bytes_.load(), received_bytes_.load() }; }
    void interrupt() {
        interrupted_.store(true);
#ifdef _WIN32
        for (auto handle : free_) if (handle) SetEvent(handle);
#endif
    }
    static std::shared_ptr<SharedMemoryWire> create() {
#ifdef _WIN32
        auto out = std::shared_ptr<SharedMemoryWire>(new SharedMemoryWire(true));
        out->lane_ = 0;
        out->name_ = "Local\\illama-";
        std::random_device random;
        const char hex[] = "0123456789abcdef";
        for (int i = 0; i < 64; ++i) out->name_ += hex[random() & 15];
        out->mapping_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, (DWORD) mapping_bytes, out->name_.c_str());
        if (!out->mapping_ || GetLastError() == ERROR_ALREADY_EXISTS) return {};
        out->view_ = (Header *) MapViewOfFile(out->mapping_, FILE_MAP_ALL_ACCESS, 0, 0, mapping_bytes);
        if (!out->view_) return {};
        std::memset(out->view_, 0, sizeof(Header));
        out->view_->signature = magic; out->view_->size = mapping_bytes;
        for (unsigned lane = 0; lane < 2; ++lane) {
            const std::string event = out->name_ + "-free-" + std::to_string(lane);
            out->free_[lane] = CreateEventA(nullptr, FALSE, FALSE, event.c_str());
            if (!out->free_[lane] || GetLastError() == ERROR_ALREADY_EXISTS) return {};
        }
        return out;
#else
        return {};
#endif
    }
    static std::shared_ptr<SharedMemoryWire> open(const std::string & name) {
#ifdef _WIN32
        if (name.size() != 77 || name.rfind("Local\\illama-", 0) != 0 || name.find_first_not_of("0123456789abcdef", 13) != std::string::npos) return {};
        auto out = std::shared_ptr<SharedMemoryWire>(new SharedMemoryWire(false));
        out->lane_ = 1; out->name_ = name;
        out->mapping_ = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
        if (!out->mapping_) return {};
        out->view_ = (Header *) MapViewOfFile(out->mapping_, FILE_MAP_ALL_ACCESS, 0, 0, mapping_bytes);
        if (!out->view_ || out->view_->signature != magic || out->view_->size != mapping_bytes) return {};
        for (unsigned lane = 0; lane < 2; ++lane) {
            const std::string event = name + "-free-" + std::to_string(lane);
            out->free_[lane] = OpenEventA(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, event.c_str());
            if (!out->free_[lane]) return {};
        }
        return out;
#else
        (void) name;
        return {};
#endif
    }
    void send(const void * prefix, size_t prefix_bytes, const Bytes & data, int timeout,
              const std::function<void(const Bytes &)> & control) {
#ifdef _WIN32
        const size_t total = prefix_bytes + data.size();
        if (total > max_frame || prefix_bytes > 16 || !total) throw std::runtime_error("invalid shared frame size");
        size_t at = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
        while (at < total) {
            const uint64_t tag = ++sent_;
            const size_t index = (size_t) ((tag - 1) % slots);
            while (load(&view_->ready[lane_][index]) != 0) {
                if (interrupted_.load() || std::chrono::steady_clock::now() >= deadline) throw NetworkError("shared frame send interrupted or timed out");
                if (WaitForSingleObject(free_[lane_], 100) == WAIT_FAILED) throw NetworkError("shared frame wait failed");
            }
            if (interrupted_.load()) throw NetworkError("shared frame send interrupted");
            const size_t count = std::min(chunk_bytes, total - at);
            auto * dst = slot(lane_, index);
            const size_t from_prefix = at < prefix_bytes ? std::min(count, prefix_bytes - at) : 0;
            if (from_prefix) std::memcpy(dst, (const uint8_t *) prefix + at, from_prefix);
            if (count > from_prefix) std::memcpy(dst + from_prefix, data.data() + at + from_prefix - prefix_bytes, count - from_prefix);
            InterlockedExchange64(&view_->ready[lane_][index], (LONG64) tag);
            Bytes header; put(header, (uint64_t) Kind::ResumeData); put(header, total); put(header, at); put(header, tag); put(header, count);
            control(header);
            sent_bytes_.fetch_add(count);
            at += count;
        }
#else
        (void) prefix; (void) prefix_bytes; (void) data; (void) timeout; (void) control;
        throw std::runtime_error("shared memory transport is unavailable");
#endif
    }
    Frame receive(Bytes header, bool unwrap, const std::function<Bytes()> & next) {
#ifdef _WIN32
        Frame out { Kind::ResumeData, {} };
        size_t total = 0, at = 0, prefix = 0;
        for (;;) {
            size_t p = 0;
            const auto kind = get(header, p), size = get(header, p), offset = get(header, p), tag = get(header, p), count = get(header, p);
            end(header, p);
            if (kind != (uint64_t) Kind::ResumeData || !size || size > max_frame || offset != at || offset >= size || !count || count > chunk_bytes || count > size - offset ||
                    tag != received_ + 1 || (at && size != total)) throw std::runtime_error("shared frame descriptor mismatch");
            if (!at) {
                total = (size_t) size;
                prefix = unwrap ? 16 : 0;
                if (total < prefix || count < prefix) throw std::runtime_error("truncated shared resume prefix");
                out.data.resize(total - prefix);
            }
            const size_t index = (size_t) ((tag - 1) % slots);
            const unsigned lane = 1 - lane_;
            if ((uint64_t) load(&view_->ready[lane][index]) != tag) throw std::runtime_error("shared frame ownership mismatch");
            auto * src = slot(lane, index);
            const size_t skip = at == 0 ? prefix : 0;
            if (skip) {
                Bytes first(src, src + prefix); size_t q = 0;
                out.sequence = get(first, q); out.inner_kind = (Kind) get(first, q);
            }
            if (count > skip) std::memcpy(out.data.data() + at + skip - prefix, src + skip, (size_t) count - skip);
            InterlockedExchange64(&view_->ready[lane][index], 0);
            SetEvent(free_[lane]);
            received_ = tag; received_bytes_.fetch_add(count);
            at += (size_t) count;
            if (at == total) return out;
            header = next();
        }
#else
        (void) header; (void) unwrap; (void) next;
        throw std::runtime_error("shared memory transport is unavailable");
#endif
    }
};
} // namespace illama::net
