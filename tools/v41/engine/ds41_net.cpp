#include "ds41_net.hpp"
#include <cerrno>
#include <cstdio>
#include <chrono>
#include <random>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static int socket_error() { return WSAGetLastError(); }
static void sock_close(sock_t s) { closesocket(s); }
static void init_sockets() {
    static const bool done = [] { WSADATA w{}; if (WSAStartup(MAKEWORD(2, 2), &w)) throw std::runtime_error("WSAStartup"); return true; }();
    (void) done;
}
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fcntl.h>
using sock_t = int;
static int socket_error() { return errno; }
static void sock_close(sock_t s) { ::close(s); }
static void init_sockets() {}
#endif
namespace strata::v41::net {
// A bounded replay window per direction. ACK means a complete frame is in the surviving
// receiver queue, not that its computation finished. The queue and call stack
// survive reconnect, including partially applied cache operations and Result loss.
class Session {
    Socket wire_;
    Socket * listener_;
    std::string host_, key_, id_;
    int port_, seconds_;
    std::mutex mu_, write_;
    std::condition_variable cv_;
    std::deque<Frame> incoming_;
    struct Packet {uint64_t seq; Bytes data;};
    std::deque<std::shared_ptr<Packet>> outgoing_;
    size_t replay_bytes_=0;
    size_t queued_=0;
    uint64_t received_=0, published_=0, consumed_=0, acknowledged_=0, next_=0, epoch_=0;
    uint64_t ack_pending_=0, ack_written_=0;
    bool connected_=true, stop_=false;
    std::exception_ptr error_;
    std::thread reader_, writer_;
    void acknowledge(uint64_t ack) {
        acknowledged_=ack;
        while(!outgoing_.empty() && outgoing_.front()->seq<=ack) {
            replay_bytes_-=outgoing_.front()->data.size()+24; outgoing_.pop_front();
        }
    }
    Bytes greeting() {
        Bytes b; put_string(b,"illama-resume-v1"); put_string(b,key_); put_string(b,id_); put(b,received_); return b;
    }
    uint64_t validate(const Frame & f, bool first) {
        if(f.kind!=Kind::ResumeHello) throw std::runtime_error("session protocol mismatch; update both PCs");
        size_t p=0; auto version=get_string(f.data,p), key=get_string(f.data,p), id=get_string(f.data,p); auto ack=get(f.data,p); end(f.data,p);
        unsigned diff=(unsigned)(key.size()^key_.size());
        for(size_t i=0;i<std::max(key.size(),key_.size());++i) diff|=(i<key.size()?key[i]:0)^(i<key_.size()?key_[i]:0);
        if(version!="illama-resume-v1" || diff || id.size()!=32 || (!first && id!=id_)) throw std::runtime_error("session authentication/identity rejected");
        if(first) id_=id;
        { std::lock_guard<std::mutex> l(mu_);
          if(ack>next_ || ack<acknowledged_) throw std::runtime_error("session receive checkpoint mismatch"); }
        return ack;
    }
    void progress() {
        // Never write JSON from an IO thread: it can interleave a token line
        // emitted by the computation thread. The manager converts this stderr
        // heartbeat into a private progress event instead.
        std::fprintf(stderr,"cluster: reconnecting; session preserved\n"); std::fflush(stderr);
    }
    void recover() {
        { std::lock_guard<std::mutex> l(mu_); connected_=false; cv_.notify_all(); }
        std::fprintf(stderr,"cluster: connection lost; preserving weights and session\n");
        // Interrupt a concurrent writer before replacing the descriptor.
        wire_.interrupt();
        std::unique_lock<std::mutex> writer(write_);
        wire_.close();
        for(;;) {
            { std::lock_guard<std::mutex> l(mu_); if(stop_) return; }
            progress();
            try {
                Socket candidate=listener_?listener_->accept(2):Socket::connect(host_,port_,2);
                candidate.timeout(2);
                uint64_t ack;
                if(listener_) {
                    ack=validate(candidate.receive(),false);
                    candidate.send(Kind::ResumeHello,greeting());
                } else {
                    candidate.send(Kind::ResumeHello,greeting());
                    ack=validate(candidate.receive(),false);
                }
                candidate.timeout(seconds_);
                { std::lock_guard<std::mutex> l(mu_);
                  if(stop_) return;
                  wire_=std::move(candidate); acknowledge(ack); published_=received_; ack_written_=received_; connected_=true; ++epoch_; }
                cv_.notify_all();
                std::fprintf(stderr,"cluster: session resumed; received=%llu acknowledged=%llu\n",(unsigned long long)received_,(unsigned long long)ack);
                return;
            } catch(const std::exception & e) {
                // Reject strangers without destroying an authenticated live session.
                std::fprintf(stderr,"cluster: resume pending: %s\n",e.what());
                std::unique_lock<std::mutex> l(mu_); cv_.wait_for(l,std::chrono::seconds(1),[&]{return stop_;});
            }
        }
    }
    void run() {
        try {
            for(;;) {
                { std::lock_guard<std::mutex> l(mu_); if(stop_) return; }
                Frame f;
                try { f=wire_.receive(); }
                catch(const NetworkError &) { recover(); continue; }
                size_t p=0;
                if(f.kind==Kind::ResumeAck) {
                    const auto seq=get(f.data,p); end(f.data,p);
                    { std::lock_guard<std::mutex> l(mu_);
                      if(seq>next_ || seq<acknowledged_) throw std::runtime_error("invalid frame acknowledgement");
                      acknowledge(seq); }
                    cv_.notify_all(); continue;
                }
                if(f.kind!=Kind::ResumeData) throw std::runtime_error("expected resumable data frame");
                auto seq=get(f.data,p), kind=get(f.data,p);
                if(kind<1 || (kind>(uint64_t)Kind::Draft && kind!=(uint64_t)Kind::Memory)) throw std::runtime_error("invalid resumed frame kind");
                {
                    std::unique_lock<std::mutex> l(mu_);
                    if(seq>received_+1 || seq==0) throw std::runtime_error("session frame sequence mismatch");
                    if(seq==received_+1) {
                        cv_.wait(l,[&]{return stop_ || queued_+f.data.size()<=2*max_frame;});
                        if(stop_) return;
                        Bytes payload(f.data.begin()+p,f.data.end()); queued_+=payload.size()+24;
                        incoming_.push_back({(Kind)kind,std::move(payload)}); received_=seq;
                    }
                }
                {std::lock_guard<std::mutex> l(mu_); ack_pending_=received_;} cv_.notify_all();
            }
        } catch(...) {
            { std::lock_guard<std::mutex> l(mu_); error_=std::current_exception(); connected_=false; }
            wire_.interrupt(); cv_.notify_all();
        }
    }
public:
    Session(Socket wire, Socket * listener, std::string host, int port, int seconds, std::string key)
        : wire_(std::move(wire)), listener_(listener), host_(std::move(host)), key_(std::move(key)), port_(port), seconds_(seconds) {
        if(listener_) { acknowledged_=validate(wire_.receive(),true); wire_.send(Kind::ResumeHello,greeting()); }
        else {
            std::random_device random; static const char hex[]="0123456789abcdef";
            for(int i=0;i<32;++i) id_+=hex[random()&15];
            wire_.send(Kind::ResumeHello,greeting()); acknowledged_=validate(wire_.receive(),false);
        }
        reader_=std::thread([this]{run();});
        writer_=std::thread([this]{write_loop();});
    }
    ~Session() {
        { std::lock_guard<std::mutex> l(mu_); stop_=true; }
        cv_.notify_all(); { std::lock_guard<std::mutex> w(write_); wire_.interrupt(); }
        if(reader_.joinable()) reader_.join();
        if(writer_.joinable()) writer_.join();
    }
    void send(Kind kind,const Bytes & data) {
        if(data.size()>max_frame-16) throw std::runtime_error("resumable frame too large");
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l,[&]{return stop_||error_||replay_bytes_==0||replay_bytes_+data.size()+40<=max_frame;});
        if(error_) std::rethrow_exception(error_);
        if(stop_) throw std::runtime_error("session stopped");
        auto packet=std::make_shared<Packet>(); packet->seq=++next_;
        put(packet->data,packet->seq); put(packet->data,(uint64_t)kind); packet->data.insert(packet->data.end(),data.begin(),data.end());
        replay_bytes_+=packet->data.size()+24; outgoing_.push_back(std::move(packet)); cv_.notify_all();
    }
    uint64_t recoveries() {std::lock_guard<std::mutex> l(mu_);return epoch_;}
    void flush() {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l,[&]{return stop_||error_||acknowledged_==next_;});
        if(error_) std::rethrow_exception(error_);
        if(stop_) throw std::runtime_error("session stopped");
    }
    bool flush_for(int seconds) {
        std::unique_lock<std::mutex> l(mu_);
        return cv_.wait_for(l,std::chrono::seconds(seconds),[&]{return stop_||error_||acknowledged_==next_;}) && !error_ && acknowledged_==next_;
    }
    void write_loop() {
        uint64_t sent=0, seen_epoch=0;
        try {
            for(;;) {
                std::shared_ptr<Packet> packet; uint64_t epoch, ack=0;
                { std::unique_lock<std::mutex> l(mu_);
                  cv_.wait(l,[&]{return stop_||error_||(connected_&&(ack_pending_>ack_written_||(!outgoing_.empty()&&(seen_epoch!=epoch_||outgoing_.back()->seq>sent))));});
                  if(stop_||error_) return;
                  if(seen_epoch!=epoch_) {sent=acknowledged_;seen_epoch=epoch_;}
                  if(ack_pending_>ack_written_) ack=ack_pending_;
                  else for(auto & p:outgoing_) if(p->seq>sent) {packet=p;break;}
                  if(!packet && !ack) continue;
                  epoch=epoch_; }
                try {
                    std::lock_guard<std::mutex> w(write_);
                    { std::lock_guard<std::mutex> l(mu_); if(!connected_||epoch_!=epoch) continue; }
                    if(ack) {
                        Bytes b;put(b,ack);wire_.send(Kind::ResumeAck,b);
                        {std::lock_guard<std::mutex> l(mu_);ack_written_=ack;published_=ack;}cv_.notify_all();
                    } else {wire_.send(Kind::ResumeData,packet->data); sent=packet->seq;}
                } catch(const NetworkError &) {
                    std::lock_guard<std::mutex> w(write_); std::lock_guard<std::mutex> l(mu_);
                    if(epoch_==epoch) {connected_=false;wire_.interrupt();}
                }
            }
        } catch(...) {
            { std::lock_guard<std::mutex> l(mu_); error_=std::current_exception(); }
            wire_.interrupt(); cv_.notify_all();
        }
    }
    Frame receive() {
        std::unique_lock<std::mutex> l(mu_); cv_.wait(l,[&]{return stop_||error_||consumed_<published_;});
        if(error_) std::rethrow_exception(error_);
        if(incoming_.empty()) throw std::runtime_error("session stopped");
        auto f=std::move(incoming_.front()); incoming_.pop_front(); queued_-=f.data.size()+24; ++consumed_;
        cv_.notify_all();
        if(f.kind==Kind::Error) {
            size_t p=0;const auto recoverable=get(f.data,p);const auto message=get_string(f.data,p);end(f.data,p);
            if(recoverable==1) throw RequestError(message);
            throw std::runtime_error("peer rejected request: "+message);
        }
        return f;
    }
};
static void session_send(const std::shared_ptr<Session>& s,Kind k,const Bytes& b) {s->send(k,b);}
static Frame session_receive(const std::shared_ptr<Session>& s) {return s->receive();}
uint64_t Socket::recoveries() {return session_?session_->recoveries():0;}
void Socket::flush() {if(session_) session_->flush();}
bool Socket::flush_for(int seconds) {return !session_ || session_->flush_for(seconds);}
void Socket::interrupt() { if(fd_!=-1) ::shutdown((sock_t)fd_,2); }
Socket Socket::resumable_connect(const std::string& host,int port,int seconds,const std::string& key) {
    Socket result; result.session_=std::make_shared<Session>(connect(host,port,seconds),nullptr,host,port,seconds,key); return result;
}
Socket Socket::resumable_accept(int seconds,const std::string& key) {
    Socket result; result.session_=std::make_shared<Session>(accept(seconds),this,"",0,seconds,key); return result;
}

static NetworkError failure(const char * msg) { return NetworkError(std::string(msg) + " (socket " + std::to_string(socket_error()) + ")"); }
void Socket::close() {
    session_.reset();
    if (fd_ != -1) { sock_close((sock_t) fd_); fd_ = -1; }
}
Socket::~Socket() { close(); }
Socket & Socket::operator=(Socket && x) noexcept { if (this != &x) { close(); session_ = std::move(x.session_); fd_ = x.fd_; x.fd_ = -1; } return *this; }
void Socket::timeout(int seconds) {
#ifdef _WIN32
    DWORD t = (DWORD) seconds * 1000;
#else
    timeval t{seconds, 0};
#endif
    if (setsockopt((sock_t) fd_, SOL_SOCKET, SO_RCVTIMEO, (const char *) &t, sizeof(t)) ||
        setsockopt((sock_t) fd_, SOL_SOCKET, SO_SNDTIMEO, (const char *) &t, sizeof(t))) throw failure("socket timeout");
    int one = 1;
    setsockopt((sock_t) fd_, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof(one));
}
Socket Socket::connect(const std::string & host, int port, int seconds) {
    init_sockets();
    addrinfo hint{}, * ai = nullptr;
    hint.ai_family = AF_INET; hint.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hint, &ai)) throw failure("resolve peer");
    Socket out;
    for (auto * a = ai; a; a = a->ai_next) {
        Socket s((intptr_t) ::socket(a->ai_family, a->ai_socktype, a->ai_protocol));
        if (s.fd_ == -1) continue;
        s.timeout(seconds);
        // Nonblocking connect bounds each resume attempt; SO_SNDTIMEO does not
        // bound connect() on Windows.
#ifdef _WIN32
        u_long nonblock=1; ioctlsocket((sock_t)s.fd_,FIONBIO,&nonblock);
#else
        int old_flags=fcntl((sock_t)s.fd_,F_GETFL,0); fcntl((sock_t)s.fd_,F_SETFL,old_flags|O_NONBLOCK);
#endif
        bool ok=::connect((sock_t)s.fd_,a->ai_addr,(int)a->ai_addrlen)==0;
        if(!ok) {
            fd_set wr,err;FD_ZERO(&wr);FD_ZERO(&err);FD_SET((sock_t)s.fd_,&wr);FD_SET((sock_t)s.fd_,&err);
            timeval wait{seconds,0};
            if(::select((int)s.fd_+1,nullptr,&wr,&err,&wait)>0) {
                int value=0;
#ifdef _WIN32
                int length=sizeof(value);
#else
                socklen_t length=sizeof(value);
#endif
                ok=getsockopt((sock_t)s.fd_,SOL_SOCKET,SO_ERROR,(char*)&value,&length)==0 && value==0;
            }
        }
#ifdef _WIN32
        nonblock=0;ioctlsocket((sock_t)s.fd_,FIONBIO,&nonblock);
#else
        fcntl((sock_t)s.fd_,F_SETFL,old_flags);
#endif
        if(ok) {out=std::move(s);break;}
    }
    freeaddrinfo(ai);
    if (out.fd_ == -1) throw failure("connect peer");
    return out;
}
Socket Socket::listen(const std::string & ip, int port) {
    init_sockets();
    Socket s((intptr_t) ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
    if (s.fd_ == -1) throw failure("create listener");
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons((uint16_t) port);
    if (inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) != 1) throw std::runtime_error("bind must be a numeric IPv4 address");
    int one = 1;
#ifdef _WIN32
    setsockopt((sock_t) s.fd_, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *) &one, sizeof(one));
#else
    setsockopt((sock_t) s.fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
    if (::bind((sock_t) s.fd_, (sockaddr *) &addr, sizeof(addr)) || ::listen((sock_t) s.fd_, 1)) throw failure("listen");
    return s;
}
Socket Socket::accept(int seconds) {
    fd_set set; FD_ZERO(&set); FD_SET((sock_t)fd_, &set); timeval wait{seconds,0};
    if (::select((int)fd_+1,&set,nullptr,nullptr,&wait)<=0) throw NetworkError("accept timed out");
    auto f = ::accept((sock_t) fd_, nullptr, nullptr);
    if ((intptr_t) f == -1) throw failure("accept");
    Socket s((intptr_t) f); s.timeout(seconds); return s;
}
void Socket::exact(void * data, size_t bytes, bool writing) {
    auto * p = (char *) data;
    while (bytes) {
        const int n = (int) std::min<size_t>(bytes, 1 << 20);
#if defined(MSG_NOSIGNAL)
        const int flags = writing ? MSG_NOSIGNAL : 0;
#else
        const int flags = 0;
#endif
        const int got = writing ? (int) ::send((sock_t) fd_, p, n, flags) : (int) ::recv((sock_t) fd_, p, n, 0);
        if (got == 0) throw NetworkError("peer disconnected");
        if (got < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            throw failure(writing ? "send" : "receive");
        }
        p += got; bytes -= (size_t) got;
    }
}
void Socket::send(Kind kind, const Bytes & data) {
    if (session_) { session_send(session_,kind,data); return; }
    if (data.size() > max_frame) throw std::runtime_error("frame too large");
    Bytes header; put(header, 0x3150435431345344ull); put(header, (uint64_t) kind); put(header, data.size());
    exact(header.data(), header.size(), true);
    if (!data.empty()) exact((void *) data.data(), data.size(), true);
}
Frame Socket::receive() {
    if (session_) return session_receive(session_);
    Bytes h(24); exact(h.data(), h.size(), false); size_t p = 0;
    if (get(h, p) != 0x3150435431345344ull) throw std::runtime_error("wire magic/protocol mismatch");
    const auto k = get(h, p), n = get(h, p);
    if (k < 1 || k > (uint64_t) Kind::Memory || n > max_frame) throw std::runtime_error("invalid frame header");
    Frame out{(Kind) k, Bytes((size_t) n)};
    if (n) exact(out.data.data(), out.data.size(), false);
    if (out.kind == Kind::Error) throw std::runtime_error("peer rejected request");
    return out;
}
void Sender::run() {
    try {
        for (;;) {
            Job f;
            { std::unique_lock<std::mutex> l(mu_); cv_.wait(l, [&] { return stop_ || !queue_.empty(); });
              if (queue_.empty() && stop_) break;
              f = std::move(queue_.front()); queue_.pop_front(); busy_ = true; }
            if(f.prepare) f.data=f.prepare();
            socket_.send(f.kind, f.data);
            { std::lock_guard<std::mutex> l(mu_); bytes_ -= f.charge; busy_ = false; }
            cv_.notify_all();
        }
    } catch (...) { std::lock_guard<std::mutex> l(mu_); error_ = std::current_exception(); queue_.clear(); cv_.notify_all(); }
}
Sender::~Sender() {
    { std::lock_guard<std::mutex> l(mu_); stop_ = true; }
    cv_.notify_all(); thread_.join();
}
void Sender::send(Kind kind, Bytes data) {
    if (data.size() > max_frame) throw std::runtime_error("frame too large");
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l, [&] { return error_ || bytes_ == 0 || bytes_ + data.size() + 24 <= max_frame; });
    if (error_) std::rethrow_exception(error_);
    const size_t charge=data.size()+24; bytes_ += charge; queue_.push_back({kind, std::move(data), {}, charge}); cv_.notify_all();
}
void Sender::send_deferred(Kind kind, size_t bytes, std::function<Bytes()> prepare) {
    if(bytes>max_frame) throw std::runtime_error("frame too large");
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l,[&]{return error_ || bytes_==0 || bytes_+bytes+24<=max_frame;});
    if(error_) std::rethrow_exception(error_);
    bytes_+=bytes+24; queue_.push_back({kind,{},std::move(prepare),bytes+24}); cv_.notify_all();
}
void Sender::flush() {
    std::unique_lock<std::mutex> l(mu_); cv_.wait(l, [&] { return error_ || (queue_.empty() && !busy_); });
    if (error_) std::rethrow_exception(error_);
    l.unlock(); socket_.flush();
}
} // namespace
