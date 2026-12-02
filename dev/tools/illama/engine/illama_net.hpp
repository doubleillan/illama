#pragma once
// Ordered frames with authenticated, process-local session resumption.
// Acknowledged frames remain queued/applied exactly once while both processes live.
#include <algorithm>
#include <atomic>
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

namespace illama::net {
class Bytes : public std::vector<uint8_t> {
    using Base = std::vector<uint8_t>;
public:
    using Base::operator=;
    Bytes() = default;
    explicit Bytes(size_t size);
    Bytes(size_t size, uint8_t value);
    Bytes(std::initializer_list<uint8_t> values) : Base(values) {}
    template<class Iterator> Bytes(Iterator first, Iterator last) : Base(first,last) {}
    Bytes(const Bytes &) = default;
    Bytes(Bytes &&) noexcept = default;
    Bytes(const Base & other) : Base(other) {}
    Bytes(Base && other) noexcept : Base(std::move(other)) {}
    Bytes & operator=(const Bytes &) = default;
    Bytes & operator=(Bytes &&) noexcept = default;
    ~Bytes();
};
enum class Kind : uint32_t { Hello = 1, Ready, Step, Patch, Handoff, StepEnd, Result, Context, Reset, Quit, Error,
    SavePrefix, LoadPrefix, Snapshot, Rollback, Commit, Draft, ResumeHello, ResumeData, ResumeAck, Memory, Truncate, KvLayers, KvRows,
    StepData, HandoffEnd, RoutePlan, LocalData, KvSync, PackedKv, MemoryCache, MoveExperts, SetLruPolicy, Count };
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
struct Frame {
    Kind kind;
    Bytes data;
    uint64_t sequence = 0;
    Kind inner_kind = Kind::Hello;
};
class Session;
class SharedMemoryWire;
class LocalEndpoint;
class NetworkError : public std::runtime_error { public: using std::runtime_error::runtime_error; };
class RequestError : public std::runtime_error { public: using std::runtime_error::runtime_error; };
class Socket {
    std::shared_ptr<Session> session_;
    std::shared_ptr<LocalEndpoint> local_;
    std::shared_ptr<SharedMemoryWire> shared_;
    intptr_t fd_ = -1;
    int timeout_sec_ = 120;
    std::atomic<bool> iocp_bound_{false};
    std::mutex iocp_mu_;
    void prepare_iocp();
    bool same_host() const;
    void prepare_shared();
    std::string shared_offer() const;
    void negotiate_shared(const std::string & name, bool acceptor);
    void exact(void * data, size_t bytes, bool write);
    void send_frame(Kind kind, const void * prefix, size_t prefix_bytes, const Bytes & data);
    Frame receive_frame(bool unwrap);
    friend class Session;
public:
    Socket() = default;
    explicit Socket(intptr_t fd) : fd_(fd) {}
    ~Socket();
    Socket(const Socket &) = delete;
    Socket & operator=(const Socket &) = delete;
    Socket(Socket && x) noexcept : session_(std::move(x.session_)), local_(std::move(x.local_)), shared_(std::move(x.shared_)), fd_(x.fd_), timeout_sec_(x.timeout_sec_), iocp_bound_(x.iocp_bound_.load()) { x.fd_ = -1;x.iocp_bound_=false; }
    Socket & operator=(Socket && x) noexcept;
    static Socket connect(const std::string & host, int port, int timeout_sec);
    static Socket listen(const std::string & ip, int port, int backlog = 1);
    Socket accept(int timeout_sec);
    void timeout(int seconds);
    void close();
    void interrupt();
    void flush();
    bool flush_for(int seconds); // bounded terminal error delivery
    uint64_t recoveries();
    std::pair<uint64_t,uint64_t> shared_counts();
    static Socket resumable_connect(const std::string & host, int port, int seconds, const std::string & key);
    Socket resumable_accept(int seconds, const std::string & key);
    friend class Hub;
    void send(Kind kind, const Bytes & data);
    void send(Kind kind, Bytes && data);
    Frame receive();
    bool try_receive(Frame & frame);
    bool ordered() const { return session_ != nullptr || local_ != nullptr; }
    std::pair<uint64_t,uint64_t> local_counts();
    static std::pair<size_t,Frame> receive_any(const std::vector<Socket*> & sockets);
};
// One listening port for many resumable sessions (the stages one PC runs): accept() hands out each new session, and a
// session that reconnects gets its own connection back by its id, whichever session that is.
class Hub {
public:
    Hub(const std::string & ip, int port, std::string key);
    ~Hub();
    Hub(const Hub &) = delete;
    Hub & operator=(const Hub &) = delete;
    Socket accept(int seconds);   ///< the next new authenticated session; NetworkError when none comes in time
    struct Impl;
private:
    std::shared_ptr<Impl> impl_;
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
    bool direct_ = false;
    std::exception_ptr error_;
    std::thread thread_;
    void run();
public:
    explicit Sender(Socket & s);
    ~Sender();
    void send(Kind kind, Bytes data);
    void send_deferred(Kind kind, size_t bytes, std::function<Bytes()> prepare);
    void drain();
    void flush();
};
} // namespace
