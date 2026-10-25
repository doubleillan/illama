#pragma once
// Ordered frames with authenticated, process-local session resumption.
// Acknowledged frames remain queued/applied exactly once while both processes live.
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::v41::net {
using Bytes = std::vector<uint8_t>;
enum class Kind : uint32_t { Hello = 1, Ready, Step, Patch, Handoff, StepEnd, Result, Context, Reset, Quit, Error,
    SavePrefix, LoadPrefix, Snapshot, Rollback, Commit, Draft, ResumeHello, ResumeData, ResumeAck, Memory };
constexpr uint64_t max_frame = 64ull << 20;
inline void put(Bytes & b, uint64_t n) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (n >> (8 * i))); }
inline uint64_t get(const Bytes & b, size_t & p) {
    if (p > b.size() || b.size() - p < 8) throw std::runtime_error("truncated integer");
    uint64_t n = 0; for (int i = 0; i < 8; ++i) n |= (uint64_t) b[p++] << (8 * i); return n;
}
inline void put_string(Bytes & b, const std::string & s) { put(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
inline std::string get_string(const Bytes & b, size_t & p) {
    const auto n = get(b, p); if (n > b.size() - p) throw std::runtime_error("truncated string");
    std::string s((const char *) b.data() + p, (size_t) n); p += (size_t) n; return s;
}
inline void end(const Bytes & b, size_t p) { if (p != b.size()) throw std::runtime_error("unexpected trailing bytes"); }
struct Frame { Kind kind; Bytes data; };
class Session;
class NetworkError : public std::runtime_error { public: using std::runtime_error::runtime_error; };
class RequestError : public std::runtime_error { public: using std::runtime_error::runtime_error; };
class Socket {
    std::shared_ptr<Session> session_;
    intptr_t fd_ = -1;
    void exact(void * data, size_t bytes, bool write);
public:
    Socket() = default;
    explicit Socket(intptr_t fd) : fd_(fd) {}
    ~Socket();
    Socket(const Socket &) = delete;
    Socket & operator=(const Socket &) = delete;
    Socket(Socket && x) noexcept : session_(std::move(x.session_)), fd_(x.fd_) { x.fd_ = -1; }
    Socket & operator=(Socket && x) noexcept;
    static Socket connect(const std::string & host, int port, int timeout_sec);
    static Socket listen(const std::string & ip, int port);
    Socket accept(int timeout_sec);
    void timeout(int seconds);
    void close();
    void interrupt();
    void flush();
    bool flush_for(int seconds); // bounded terminal error delivery
    uint64_t recoveries();
    static Socket resumable_connect(const std::string & host, int port, int seconds, const std::string & key);
    Socket resumable_accept(int seconds, const std::string & key);
    void send(Kind kind, const Bytes & data);
    Frame receive();
};
// One writer thread owns send(). Deferred payloads retain their copy buffers and
// completion fences; the bounded FIFO never sends a later frame past them.
class Sender {
    Socket & socket_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct Job { Kind kind; Bytes data; std::function<Bytes()> prepare; size_t charge; };
    std::deque<Job> queue_;
    size_t bytes_ = 0;
    bool busy_ = false, stop_ = false;
    std::exception_ptr error_;
    std::thread thread_;
    void run();
public:
    explicit Sender(Socket & s) : socket_(s), thread_([this] { run(); }) {}
    ~Sender();
    void send(Kind kind, Bytes data);
    void send_deferred(Kind kind, size_t bytes, std::function<Bytes()> prepare);
    void flush();
};
} // namespace
