#include "illama_net.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <chrono>
#include <map>
#include <random>
#include <set>
#include <cstdlib>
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
#include <sys/uio.h>
#include <unistd.h>
#include <fcntl.h>
using sock_t = int;
static int socket_error() { return errno; }
static void sock_close(sock_t s) { ::close(s); }
static void init_sockets() {}
#endif
#include "illama_shm.hpp"
#include "illama_iocp.hpp"
#include "illama_kv_codec.hpp"
namespace illama::net {
namespace {
struct BytePool {
    std::mutex mutex;
    std::multimap<size_t, std::vector<uint8_t>> free;
    size_t bytes = 0;
    bool enabled = [] { const char * value=std::getenv("ILLAMA_CLUSTER_BUFFER_POOL");return value && std::strcmp(value,"1")==0; }();
};
BytePool & byte_pool() { static auto * pool = new BytePool; return *pool; }
void borrow_bytes(std::vector<uint8_t> & out, size_t size) {
    auto & pool=byte_pool();
    if (!pool.enabled || size<1024 || size>(4u<<20)) return;
    std::lock_guard<std::mutex> lock(pool.mutex);
    auto found=pool.free.lower_bound(size);
    if (found==pool.free.end() || found->first>2*size) return;
    pool.bytes-=found->first;
    out=std::move(found->second);
    pool.free.erase(found);
}
constexpr size_t shared_min_frame_bytes = 64ull << 10;
struct Activity {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<unsigned> waiters{0};
    uint64_t epoch=0;
};
Activity & activity() {static Activity a;return a;}
void notify_activity() {
    auto & a=activity();
    if(!a.waiters.load()) return;
    {std::lock_guard<std::mutex> l(a.mu);++a.epoch;}a.cv.notify_all();
}
}
Bytes::Bytes(size_t size) { borrow_bytes(*this,size); resize(size); }
Bytes::Bytes(size_t size,uint8_t value) { borrow_bytes(*this,size); assign(size,value); }
Bytes::~Bytes() {
    try {
        auto & pool=byte_pool();const size_t cap=capacity();
        if (!pool.enabled || cap<1024 || cap>(4u<<20)) return;
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (pool.bytes+cap>(32u<<20)) return;
        clear();
        pool.free.emplace(cap,std::move(static_cast<std::vector<uint8_t>&>(*this)));
        pool.bytes+=cap;
    } catch (...) {}
}
// A bounded replay window per direction. ACK means a complete frame is in the surviving
// receiver queue, not that its computation finished. The queue and call stack
// survive reconnect, including partially applied cache operations and Result loss.
// a reconnection of the session with this id, with its first frame (the accepting side)
using Wire = std::pair<Socket, Frame>;
using Rewire = std::function<Wire(const std::string & id, int seconds)>;
class Session {
    Socket wire_;
    Rewire rewire_;   // the accepting side: where a reconnection comes from (empty: this side connects)
    std::string host_, key_, id_;
    int port_, seconds_;
    std::mutex mu_, write_;
    std::condition_variable cv_;
    std::deque<Frame> incoming_;
    struct Packet {uint64_t seq; Kind kind; Bytes data;};
    std::deque<std::shared_ptr<Packet>> outgoing_;
    size_t replay_bytes_=0;
    size_t queued_=0;
    uint64_t received_=0, published_=0, consumed_=0, acknowledged_=0, next_=0, epoch_=0;
    uint64_t ack_pending_=0, ack_written_=0;
    bool connected_=true, stop_=false;
    std::exception_ptr error_;
    std::thread reader_, writer_;
    std::pair<uint64_t,uint64_t> shared_retired_ {0,0};
    std::shared_ptr<SharedMemoryWire> shared_current_;
    uint64_t peer_codecs_=0;
    bool compress_kv_=[] {const char * value=std::getenv("ILLAMA_CLUSTER_KV_COMPRESSION");return value&&std::strcmp(value,"1")==0;}();
    void acknowledge(uint64_t ack) {
        acknowledged_=ack;
        while(!outgoing_.empty() && outgoing_.front()->seq<=ack) {
            replay_bytes_-=outgoing_.front()->data.size()+40; outgoing_.pop_front();
        }
    }
    Bytes greeting(const Socket & wire) {
        Bytes b; put_string(b,"illama-resume-v1"); put_string(b,key_); put_string(b,id_); put(b,received_);
        const auto offer=wire.shared_offer();
        if(!offer.empty()) {put_string(b,"illama-shm/1");put_string(b,offer);}
        if(compress_kv_ || peer_codecs_) {put_string(b,"illama-kv-codec/1");put(b,kv_codec::supported());}
        return b;
    }
    uint64_t validate(const Frame & f, bool first, Socket & wire) {
        if(f.kind!=Kind::ResumeHello) throw std::runtime_error("session protocol mismatch; update both PCs");
        size_t p=0; auto version=get_string(f.data,p), key=get_string(f.data,p), id=get_string(f.data,p); auto ack=get(f.data,p);
        std::string offer;
        uint64_t codecs=0;
        while(p<f.data.size()) {
            const auto capability=get_string(f.data,p);
            if(capability=="illama-shm/1") offer=get_string(f.data,p);
            else if(capability=="illama-kv-codec/1") codecs=get(f.data,p)&kv_codec::supported();
            else throw std::runtime_error("unknown transport capability; update both PCs");
        }
        end(f.data,p);
        unsigned diff=(unsigned)(key.size()^key_.size());
        for(size_t i=0;i<std::max(key.size(),key_.size());++i) diff|=(i<key.size()?key[i]:0)^(i<key_.size()?key_[i]:0);
        if(version!="illama-resume-v1" || diff || id.size()!=32 || (!first && id!=id_)) throw std::runtime_error("session authentication/identity rejected");
        if(first) id_=id;
        { std::lock_guard<std::mutex> l(mu_);
          if(ack>next_ || ack<acknowledged_) throw std::runtime_error("session receive checkpoint mismatch"); }
        wire.negotiate_shared(offer,(bool)rewire_);
        peer_codecs_=codecs;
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
        const auto shared=wire_.shared_counts();
        {std::lock_guard<std::mutex> l(mu_);shared_retired_.first+=shared.first;shared_retired_.second+=shared.second;shared_current_.reset();}
        wire_.close();
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(std::max(seconds_,1));
        for(;;) {
            { std::lock_guard<std::mutex> l(mu_); if(stop_) return; }
            if(std::chrono::steady_clock::now()>=deadline) throw NetworkError("session reconnect deadline exceeded");
            progress();
            try {
                Socket candidate;
                uint64_t ack;
                if(rewire_) {
                    Wire w=rewire_(id_,2);
                    candidate=std::move(w.first);
                    ack=validate(w.second,false,candidate);
                    candidate.send(Kind::ResumeHello,greeting(candidate));
                } else {
                    candidate=Socket::connect(host_,port_,2);
                    candidate.timeout(2);
                    candidate.prepare_shared();
                    candidate.send(Kind::ResumeHello,greeting(candidate));
                    ack=validate(candidate.receive(),false,candidate);
                }
                candidate.timeout(seconds_);
                { std::lock_guard<std::mutex> l(mu_);
                  if(stop_) return;
                  wire_=std::move(candidate); shared_current_=wire_.shared_; acknowledge(ack); published_=received_; ack_written_=received_; connected_=true; ++epoch_; }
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
                try { f=wire_.receive_frame(true); }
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
                const auto seq=f.sequence;
                if(f.inner_kind==Kind::PackedKv) {
                    if(!peer_codecs_) throw std::runtime_error("unnegotiated compressed KV frame");
                    f.data=kv_codec::decode(f.data,peer_codecs_);f.inner_kind=Kind::KvRows;
                }
                const auto kind=(uint64_t)f.inner_kind;
                if(kind<(uint64_t)Kind::Hello || kind>=(uint64_t)Kind::Count || kind==(uint64_t)Kind::LocalData || (kind>=(uint64_t)Kind::ResumeHello && kind<=(uint64_t)Kind::ResumeAck)) throw std::runtime_error("invalid resumed frame kind");
                {
                    std::unique_lock<std::mutex> l(mu_);
                    if(seq>received_+1 || seq==0) throw std::runtime_error("session frame sequence mismatch");
                    if(seq==received_+1) {
                        cv_.wait(l,[&]{return stop_ || queued_+f.data.size()<=2*max_frame;});
                        if(stop_) return;
                        queued_+=f.data.size()+24;
                        incoming_.push_back({(Kind)kind,std::move(f.data)}); received_=seq;
                        published_=received_;
                    }
                }
                {std::lock_guard<std::mutex> l(mu_); ack_pending_=received_;} cv_.notify_all();notify_activity();
            }
        } catch(...) {
            { std::lock_guard<std::mutex> l(mu_); error_=std::current_exception(); connected_=false; }
            wire_.interrupt(); cv_.notify_all();notify_activity();
        }
    }
public:
    bool request_resume(const Frame & f) {
        // A surviving peer may reconnect before this side's old receive times
        // out. Authenticate its identity/checkpoint before waking that receive.
        size_t p=0;
        if(f.kind!=Kind::ResumeHello) return false;
        const auto version=get_string(f.data,p), key=get_string(f.data,p), id=get_string(f.data,p);
        const auto ack=get(f.data,p);
        unsigned diff=(unsigned)(key.size()^key_.size());
        for(size_t i=0;i<std::max(key.size(),key_.size());++i) diff|=(i<key.size()?key[i]:0)^(i<key_.size()?key_[i]:0);
        std::lock_guard<std::mutex> l(mu_);
        if(version!="illama-resume-v1" || diff || id!=id_ || ack>next_ || ack<acknowledged_ || stop_ || error_) return false;
        if(connected_) {connected_=false;wire_.interrupt();cv_.notify_all();}
        return true;
    }
    void interrupt() {
        {std::lock_guard<std::mutex> l(mu_);stop_=true;}
        wire_.interrupt();cv_.notify_all();notify_activity();
    }
    // first: the accepting side's first frame when it was already read (a Hub reads it to route the connection)
    Session(Socket wire, Rewire rewire, const Frame * first, std::string host, int port, int seconds, std::string key)
        : wire_(std::move(wire)), rewire_(std::move(rewire)), host_(std::move(host)), key_(std::move(key)), port_(port), seconds_(seconds) {
        if(rewire_) { acknowledged_=validate(first?*first:wire_.receive(),true,wire_); wire_.send(Kind::ResumeHello,greeting(wire_)); }
        else {
            std::random_device random; static const char hex[]="0123456789abcdef";
            for(int i=0;i<32;++i) id_+=hex[random()&15];
            wire_.prepare_shared();
            wire_.send(Kind::ResumeHello,greeting(wire_)); acknowledged_=validate(wire_.receive(),false,wire_);
        }
        shared_current_=wire_.shared_;
        reader_=std::thread([this]{run();});
        writer_=std::thread([this]{write_loop();});
    }
    ~Session() {
        { std::lock_guard<std::mutex> l(mu_); stop_=true; }
        cv_.notify_all(); wire_.interrupt(); // wake a blocked writer before joining it
        if(reader_.joinable()) reader_.join();
        if(writer_.joinable()) writer_.join();
    }
    void send(Kind kind,Bytes data) {
        if(data.size()>max_frame-16) throw std::runtime_error("resumable frame too large");
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l,[&]{return stop_||error_||replay_bytes_==0||replay_bytes_+data.size()+40<=max_frame;});
        if(error_) std::rethrow_exception(error_);
        if(stop_) throw std::runtime_error("session stopped");
        auto packet=std::make_shared<Packet>(); packet->seq=++next_;
        packet->kind=kind; packet->data=std::move(data);
        replay_bytes_+=packet->data.size()+40; outgoing_.push_back(std::move(packet)); cv_.notify_all();
    }
    uint64_t recoveries() {std::lock_guard<std::mutex> l(mu_);return epoch_;}
    std::pair<uint64_t,uint64_t> shared_counts() {
        std::lock_guard<std::mutex> l(mu_);
        const auto current=shared_current_?shared_current_->counts():std::pair<uint64_t,uint64_t>{0,0};
        return {shared_retired_.first+current.first,shared_retired_.second+current.second};
    }
    void flush() {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l,[&]{return stop_||error_||(acknowledged_==next_ && ack_written_>=consumed_);});
        if(error_) std::rethrow_exception(error_);
        if(stop_) throw std::runtime_error("session stopped");
    }
    bool flush_for(int seconds) {
        std::unique_lock<std::mutex> l(mu_);
        return cv_.wait_for(l,std::chrono::seconds(seconds),[&]{return stop_||error_||(acknowledged_==next_ && ack_written_>=consumed_);}) && !error_ && acknowledged_==next_ && ack_written_>=consumed_;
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
                        {std::lock_guard<std::mutex> l(mu_);ack_written_=ack;}cv_.notify_all();
                    } else {
                        Bytes packed;
                        const bool compressed=compress_kv_ && peer_codecs_ && packet->kind==Kind::KvRows && kv_codec::encode(packet->data,peer_codecs_,packed);
                        const auto kind=compressed?Kind::PackedKv:packet->kind;
                        uint8_t prefix[16];
                        for(int i=0;i<8;++i) {prefix[i]=(uint8_t)(packet->seq>>(8*i));prefix[8+i]=(uint8_t)((uint64_t)kind>>(8*i));}
                        wire_.send_frame(Kind::ResumeData,prefix,sizeof(prefix),compressed?packed:packet->data); sent=packet->seq;
                    }
                } catch(const NetworkError &) {
                    std::lock_guard<std::mutex> w(write_); std::lock_guard<std::mutex> l(mu_);
                    if(epoch_==epoch) {connected_=false;wire_.interrupt();}
                }
            }
        } catch(...) {
            { std::lock_guard<std::mutex> l(mu_); error_=std::current_exception(); }
            wire_.interrupt(); cv_.notify_all();notify_activity();
        }
    }
    bool take(Frame & out,bool block) {
        std::unique_lock<std::mutex> l(mu_);
        if(block) cv_.wait(l,[&]{return stop_||error_||consumed_<published_;});
        if(error_) std::rethrow_exception(error_);
        if(incoming_.empty()) {
            if(stop_) throw std::runtime_error("session stopped");
            return false;
        }
        auto f=std::move(incoming_.front()); incoming_.pop_front(); queued_-=f.data.size()+24; ++consumed_;
        cv_.notify_all();
        if(f.kind==Kind::Error) {
            size_t p=0;const auto recoverable=get(f.data,p);const auto message=get_string(f.data,p);end(f.data,p);
            if(recoverable==1) throw RequestError(message);
            throw std::runtime_error("peer rejected request: "+message);
        }
        out=std::move(f);return true;
    }
    Frame receive() {Frame f;take(f,true);return f;}
    bool try_receive(Frame & f) {return take(f,false);}
};

// Same-process links retain the ordered protocol, but move payload ownership directly.
// No TCP, frame encoding, resume log, or shared-memory copy on this path.
class LocalEndpoint {
    struct Pipe {std::mutex mu;std::condition_variable cv;std::deque<Frame> q[2];size_t bytes[2]={0,0};bool closed[2]={false,false};uint64_t sent[2]={0,0},received[2]={0,0};};
    std::shared_ptr<Pipe> p_;int side_;int timeout_;
public:
    LocalEndpoint(std::shared_ptr<Pipe> p,int side,int timeout):p_(std::move(p)),side_(side),timeout_(timeout) {}
    static auto pair(int timeout) {auto p=std::make_shared<Pipe>();return std::make_pair(std::make_shared<LocalEndpoint>(p,0,timeout),std::make_shared<LocalEndpoint>(p,1,timeout));}
    ~LocalEndpoint(){close();}
    void close(){std::lock_guard<std::mutex> l(p_->mu);p_->closed[side_]=true;p_->cv.notify_all();notify_activity();}
    void send(Kind kind,Bytes b) {
        if(b.size()>max_frame)throw std::runtime_error("local frame exceeds limit");
        const int dst=1-side_;std::unique_lock<std::mutex> l(p_->mu);
        if(!p_->cv.wait_for(l,std::chrono::seconds(timeout_),[&]{return p_->closed[dst]||p_->closed[side_]||(p_->q[dst].size()<1024&&(p_->bytes[dst]==0||p_->bytes[dst]+b.size()<=(16ull<<20)));}))throw NetworkError("local send timed out");
        if(p_->closed[dst]||p_->closed[side_])throw NetworkError("local execution endpoint closed");
        p_->bytes[dst]+=b.size();p_->sent[side_]+=b.size();p_->q[dst].push_back({kind,std::move(b)});p_->cv.notify_all();notify_activity();
    }
    bool take(Frame & f,bool block) {
        std::unique_lock<std::mutex> l(p_->mu);
        if(block&&!p_->cv.wait_for(l,std::chrono::seconds(timeout_),[&]{return !p_->q[side_].empty()||p_->closed[0]||p_->closed[1];}))throw NetworkError("local receive timed out");
        if(p_->q[side_].empty()){if(p_->closed[0]||p_->closed[1])throw NetworkError("local execution endpoint closed");return false;}
        f=std::move(p_->q[side_].front());p_->q[side_].pop_front();p_->bytes[side_]-=f.data.size();p_->received[side_]+=f.data.size();p_->cv.notify_all();
        if(f.kind==Kind::Error){size_t at=0;const auto recoverable=get(f.data,at);const auto message=get_string(f.data,at);end(f.data,at);if(recoverable==1)throw RequestError(message);throw std::runtime_error("peer rejected request: "+message);}
        return true;
    }
    std::pair<uint64_t,uint64_t> counts(){std::lock_guard<std::mutex> l(p_->mu);return {p_->sent[side_],p_->received[side_]};}
};
namespace {
struct LocalHub {std::string ip,key;std::function<Socket(int)> connect;};
std::mutex local_hubs_mu;
std::map<int,LocalHub> local_hubs;
std::unique_ptr<Socket> connect_local(const std::string & host,int port,int seconds,const std::string & key,bool verified_local=false) {
    std::lock_guard<std::mutex> l(local_hubs_mu);const auto it=local_hubs.find(port);
    if(it==local_hubs.end() || (!verified_local && host!=it->second.ip && host!="127.0.0.1" && host!="localhost"))return {};
    if(key!=it->second.key)throw std::runtime_error("local execution authentication rejected");
    return std::make_unique<Socket>(it->second.connect(seconds));
}
}
std::pair<uint64_t,uint64_t> Socket::local_counts(){return local_?local_->counts():std::pair<uint64_t,uint64_t>{0,0};}

static void session_send(const std::shared_ptr<Session>& s,Kind k,const Bytes& b) {s->send(k,b);}
static void session_send(const std::shared_ptr<Session>& s,Kind k,Bytes&& b) {s->send(k,std::move(b));}
static Frame session_receive(const std::shared_ptr<Session>& s) {return s->receive();}
uint64_t Socket::recoveries() {return session_?session_->recoveries():0;}
std::pair<uint64_t,uint64_t> Socket::shared_counts() {
    return session_?session_->shared_counts():shared_?shared_->counts():std::pair<uint64_t,uint64_t>{0,0};
}
bool Socket::same_host() const {
#ifdef _WIN32
    sockaddr_in local{},peer{};int nlocal=sizeof(local),npeer=sizeof(peer);
    return fd_!=-1 && getsockname((sock_t)fd_,(sockaddr*)&local,&nlocal)==0 &&
        getpeername((sock_t)fd_,(sockaddr*)&peer,&npeer)==0 && local.sin_family==AF_INET && peer.sin_family==AF_INET &&
        local.sin_addr.s_addr==peer.sin_addr.s_addr;
#else
    return false;
#endif
}
void Socket::prepare_shared() {
    const char * enabled=std::getenv("ILLAMA_CLUSTER_LOCAL_SHM");
    if(!enabled || std::string(enabled)!="1" || !same_host()) return;
    try {shared_=SharedMemoryWire::create();} catch(...) {shared_.reset();}
}
std::string Socket::shared_offer() const {return shared_?shared_->name():std::string();}
void Socket::negotiate_shared(const std::string & name,bool acceptor) {
    const char * enabled=std::getenv("ILLAMA_CLUSTER_LOCAL_SHM");
    if(name.empty() || !enabled || std::string(enabled)!="1" || !same_host()) {shared_.reset();return;}
    if(acceptor) {
        try {shared_=SharedMemoryWire::open(name);} catch(...) {shared_.reset();}
    } else if(!shared_ || !shared_->creator() || shared_->name()!=name) shared_.reset();
}
void Socket::flush() {if(session_) session_->flush();}
bool Socket::flush_for(int seconds) {return !session_ || session_->flush_for(seconds);}
void Socket::interrupt() {
    if(local_) local_->close();
    if(session_) session_->interrupt();
    if(shared_) shared_->interrupt();
    if(fd_!=-1) {
#ifdef _WIN32
        CancelIoEx(reinterpret_cast<HANDLE>(fd_),nullptr);
#endif
        ::shutdown((sock_t)fd_,2);
    }
}
Socket Socket::resumable_connect(const std::string& host,int port,int seconds,const std::string& key) {
    if(auto local=connect_local(host,port,seconds,key))return std::move(*local);
    Socket wire=connect(host,port,seconds);
    if(wire.same_host())if(auto local=connect_local(host,port,seconds,key,true)){wire.close();return std::move(*local);}
    Socket result; result.session_=std::make_shared<Session>(std::move(wire),Rewire(),nullptr,host,port,seconds,key); return result;
}
Socket Socket::resumable_accept(int seconds,const std::string& key) {
    // this listener serves one session: whatever connects next is its reconnection
    Rewire rewire=[this](const std::string &,int wait) { Socket c=accept(wait); c.timeout(2); Frame f=c.receive(); return Wire(std::move(c),std::move(f)); };
    Socket result; result.session_=std::make_shared<Session>(accept(seconds),std::move(rewire),nullptr,"",0,seconds,key); return result;
}

// Hub: every connection's first frame (ResumeHello: version, key, session id, checkpoint) says whose it is.  It is read
// on a thread of its own, so a peer that connects and stays silent holds up nothing else.
struct Hub::Impl {
    Socket listener;
    int port=0;
    std::deque<Socket> local_fresh;
    std::string key;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    std::deque<Wire> fresh;                        // new sessions, not yet authenticated
    std::map<std::string, std::deque<Wire>> back;  // reconnections of known sessions
    std::map<std::string,std::weak_ptr<Session>> sessions;
    std::thread loop;
    void sort(std::shared_ptr<Impl> self, Socket c) {
        std::thread([self, c = std::move(c)]() mutable {
            try {
                c.timeout(5);
                Frame f = c.receive();
                if (f.kind != Kind::ResumeHello) return;
                size_t p = 0; get_string(f.data, p); get_string(f.data, p); const auto id = get_string(f.data, p);
                std::shared_ptr<Session> session;
                {
                    std::lock_guard<std::mutex> l(self->mu);
                    if(self->stop) return;
                    auto it=self->sessions.find(id);
                    if(it!=self->sessions.end()) session=it->second.lock();
                }
                if(session && !session->request_resume(f)) return;
                std::lock_guard<std::mutex> l(self->mu);
                if(self->stop) return;
                if(session) {
                    // Superseded attempts have already timed out at the caller.
                    // Keep only the newest authenticated socket for this session.
                    auto & pending=self->back[id];pending.clear();
                    pending.push_back(Wire(std::move(c),std::move(f)));
                } else self->fresh.push_back(Wire(std::move(c),std::move(f)));
                self->cv.notify_all();
            } catch (...) {}   // a stranger or a broken connection: dropped
        }).detach();
    }
};
Hub::Hub(const std::string & ip, int port, std::string key) : impl_(std::make_shared<Impl>()) {
    impl_->listener = Socket::listen(ip, port, 64);
    impl_->key = std::move(key);impl_->port=port;
    const char * local=std::getenv("ILLAMA_LOCAL_EXECUTION_LOOP");
    if(local&&std::strcmp(local,"1")==0) {
        std::weak_ptr<Impl> weak=impl_;std::lock_guard<std::mutex> l(local_hubs_mu);
        if(local_hubs.count(port))throw std::runtime_error("duplicate local execution port");
        local_hubs.emplace(port,LocalHub{ip,impl_->key,[weak](int seconds){
            auto self=weak.lock();if(!self)throw NetworkError("local listener stopped");
            auto ends=LocalEndpoint::pair(seconds);Socket client,server;client.local_=ends.first;server.local_=ends.second;
            std::lock_guard<std::mutex> l(self->mu);if(self->stop)throw NetworkError("local listener stopped");
            self->local_fresh.push_back(std::move(server));self->cv.notify_all();return client;
        }});
        std::fprintf(stderr,"local-loop: registered process-local endpoint %s:%d\n",ip.c_str(),port);
    }
    std::weak_ptr<Impl> weak = impl_;
    impl_->loop = std::thread([weak] {
        for (;;) {
            auto self = weak.lock();
            if (!self) return;
            { std::lock_guard<std::mutex> l(self->mu); if (self->stop) return; }
            try { Socket c = self->listener.accept(1); self->sort(self, std::move(c)); }
            catch (...) {}   // nothing came in this second, or a failed accept
        }
    });
}
Hub::~Hub() {
    {std::lock_guard<std::mutex> l(local_hubs_mu);local_hubs.erase(impl_->port);}
    { std::lock_guard<std::mutex> l(impl_->mu); impl_->stop = true; impl_->fresh.clear(); impl_->back.clear(); }
    impl_->cv.notify_all();
    if (impl_->loop.joinable()) impl_->loop.join();
}
Socket Hub::accept(int seconds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    for (;;) {
        Wire w;
        {
            std::unique_lock<std::mutex> l(impl_->mu);
            if (!impl_->cv.wait_until(l, deadline, [&] { return impl_->stop || !impl_->fresh.empty() || !impl_->local_fresh.empty(); })) throw NetworkError("accept timed out");
            if (impl_->stop) throw NetworkError("the listener stopped");
            if(!impl_->local_fresh.empty()){Socket out=std::move(impl_->local_fresh.front());impl_->local_fresh.pop_front();return out;}
            w = std::move(impl_->fresh.front()); impl_->fresh.pop_front();
        }
        size_t p = 0; get_string(w.second.data, p); get_string(w.second.data, p); const auto id = get_string(w.second.data, p);
        std::weak_ptr<Impl> weak = impl_;
        Rewire rewire = [weak](const std::string & sid, int wait) {
            auto self = weak.lock();
            if (!self) throw NetworkError("the listener stopped");
            std::unique_lock<std::mutex> l(self->mu);
            if (!self->cv.wait_for(l, std::chrono::seconds(wait), [&] { return self->stop || !self->back[sid].empty(); }) || self->stop)
                throw NetworkError("no reconnection yet");
            Wire got = std::move(self->back[sid].front()); self->back[sid].pop_front();
            return got;
        };
        try {
            w.first.timeout(seconds > 0 ? seconds : 1);
            Socket result;
            result.session_ = std::make_shared<Session>(std::move(w.first), std::move(rewire), &w.second, "", 0, std::max(seconds, 1), impl_->key);
            std::lock_guard<std::mutex> l(impl_->mu);
            impl_->sessions[id]=result.session_;
            return result;
        } catch (const NetworkError &) { throw; }
        catch (const std::exception & e) {
            // a peer without the key: refused, the others keep coming
            std::fprintf(stderr, "cluster: refused a connection: %s\n", e.what());
        }
    }
}

static NetworkError failure(const char * msg) { return NetworkError(std::string(msg) + " (socket " + std::to_string(socket_error()) + ")"); }
void Socket::close() {
    local_.reset();
    session_.reset();
    if(shared_) {shared_->interrupt();shared_.reset();}
    if (fd_ != -1) { sock_close((sock_t) fd_); fd_ = -1; }
    iocp_bound_=false;
}
Socket::~Socket() { close(); }
Socket & Socket::operator=(Socket && x) noexcept { if (this != &x) { close(); session_ = std::move(x.session_); local_=std::move(x.local_); shared_=std::move(x.shared_); fd_ = x.fd_; timeout_sec_=x.timeout_sec_;iocp_bound_=x.iocp_bound_.load(); x.fd_ = -1;x.iocp_bound_=false; } return *this; }
void Socket::prepare_iocp() {
#ifdef _WIN32
    if(!iocp_bound_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(iocp_mu_);
        if(!iocp_bound_.load(std::memory_order_relaxed)) {
            completion_port().associate((sock_t)fd_);
            iocp_bound_.store(true,std::memory_order_release);
        }
    }
#endif
}
void Socket::timeout(int seconds) {
    timeout_sec_=std::max(seconds,1);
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
Socket Socket::listen(const std::string & ip, int port, int backlog) {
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
    if (::bind((sock_t) s.fd_, (sockaddr *) &addr, sizeof(addr)) || ::listen((sock_t) s.fd_, backlog)) throw failure("listen");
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
        int got;
#ifdef _WIN32
        if (iocp_enabled()) {
            prepare_iocp();
            WSABUF buffer{(ULONG)n,p};
            got=(int)completion_port().perform((sock_t)fd_,&buffer,1,writing,timeout_sec_);
        } else
#endif
        got = writing ? (int) ::send((sock_t) fd_, p, n, flags) : (int) ::recv((sock_t) fd_, p, n, 0);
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
    if(local_){local_->send(kind,Bytes(data));return;}
    if (session_) { session_send(session_,kind,data); return; }
    send_frame(kind,nullptr,0,data);
}
void Socket::send(Kind kind, Bytes && data) {
    if(local_){local_->send(kind,std::move(data));return;}
    if (session_) { session_send(session_,kind,std::move(data)); return; }
    send_frame(kind,nullptr,0,data);
}
void Socket::send_frame(Kind kind, const void * prefix, size_t prefix_bytes, const Bytes & data) {
    if (prefix_bytes > max_frame || data.size() > max_frame-prefix_bytes) throw std::runtime_error("frame too large");
    if(shared_ && kind==Kind::ResumeData && prefix_bytes+data.size()>=shared_min_frame_bytes) {
        shared_->send(prefix,prefix_bytes,data,timeout_sec_,[this](const Bytes & control){send_frame(Kind::LocalData,nullptr,0,control);});
        return;
    }
    uint8_t header[24];
    const uint64_t values[3]={0x3150435431345344ull,(uint64_t)kind,data.size()+prefix_bytes};
    for(int j=0;j<3;++j) for(int i=0;i<8;++i) header[j*8+i]=(uint8_t)(values[j]>>(8*i));
    const uint8_t * ptrs[3]={header,(const uint8_t*)prefix,data.data()};
    size_t sizes[3]={sizeof(header),prefix_bytes,data.size()};
    size_t first=0;
    while(first<3) {
        while(first<3 && !sizes[first]) ++first;
        if(first==3) break;
#ifdef _WIN32
        WSABUF bufs[3]; DWORD count=0, sent=0;
        for(size_t i=first;i<3;++i) if(sizes[i]) bufs[count++]={ (ULONG)sizes[i],(CHAR*)ptrs[i] };
        if(iocp_enabled()) {prepare_iocp();sent=completion_port().perform((sock_t)fd_,bufs,count,true,timeout_sec_);}
        else if(WSASend((sock_t)fd_,bufs,count,&sent,0,nullptr,nullptr)==SOCKET_ERROR) throw failure("send frame");
        size_t done=sent;
#else
        iovec bufs[3];size_t count=0;
        for(size_t i=first;i<3;++i) if(sizes[i]) bufs[count++]={ (void*)ptrs[i],sizes[i] };
        msghdr msg{};msg.msg_iov=bufs;msg.msg_iovlen=count;
        const auto sent=::sendmsg((sock_t)fd_,&msg,MSG_NOSIGNAL);
        if(sent<0) {if(errno==EINTR) continue;throw failure("send frame");}
        size_t done=(size_t)sent;
#endif
        if(!done) throw NetworkError("peer disconnected while sending frame");
        for(size_t i=first;i<3 && done;++i) {const size_t n=std::min(done,sizes[i]);if(n) ptrs[i]+=n;sizes[i]-=n;done-=n;}
    }
}
Frame Socket::receive_frame(bool unwrap) {
    Bytes h(24); exact(h.data(), h.size(), false); size_t p = 0;
    if (get(h, p) != 0x3150435431345344ull) throw std::runtime_error("wire magic/protocol mismatch");
    const auto k = get(h, p), n = get(h, p);
    if (k < 1 || k > (uint64_t) Kind::KvSync || n > max_frame) throw std::runtime_error("invalid frame header");
    if(k==(uint64_t)Kind::LocalData) {
        if(!shared_ || n!=40) throw std::runtime_error("unnegotiated shared frame");
        Bytes control(40);exact(control.data(),control.size(),false);
        return shared_->receive(std::move(control),unwrap,[this]{
            Bytes h(24);exact(h.data(),h.size(),false);size_t p=0;
            if(get(h,p)!=0x3150435431345344ull || get(h,p)!=(uint64_t)Kind::LocalData || get(h,p)!=40) throw std::runtime_error("shared frame continuation mismatch");
            Bytes b(40);exact(b.data(),b.size(),false);return b;
        });
    }
    if(unwrap && k==(uint64_t)Kind::ResumeData) {
        if(n<16) throw std::runtime_error("truncated resumed frame");
        Bytes prefix(16);exact(prefix.data(),prefix.size(),false);p=0;
        const auto seq=get(prefix,p), inner=get(prefix,p);
        Frame out{(Kind)k,Bytes((size_t)n-16),seq,(Kind)inner};
        if(!out.data.empty()) exact(out.data.data(),out.data.size(),false);
        return out;
    }
    Frame out{(Kind) k, Bytes((size_t) n)};
    if (n) exact(out.data.data(), out.data.size(), false);
    if (out.kind == Kind::Error) throw std::runtime_error("peer rejected request");
    return out;
}
Frame Socket::receive() {
    if(local_){Frame f;local_->take(f,true);return f;}
    if (session_) return session_receive(session_);
    return receive_frame(false);
}
bool Socket::try_receive(Frame & frame) {
    if(local_)return local_->take(frame,false);
    if(!session_) throw std::runtime_error("nonblocking receive requires an ordered session");
    return session_->try_receive(frame);
}
std::pair<size_t,Frame> Socket::receive_any(const std::vector<Socket*> & sockets) {
    if(sockets.empty()) throw std::runtime_error("receive_any has no sockets");
    auto & a=activity();
    struct Waiter {
        Activity & a;
        explicit Waiter(Activity & activity):a(activity) {++a.waiters;}
        ~Waiter() {--a.waiters;}
    } waiter(a);
    for(;;) {
        uint64_t epoch;
        {std::lock_guard<std::mutex> l(a.mu);epoch=a.epoch;}
        for(size_t i=0;i<sockets.size();++i) {
            if(!sockets[i]) throw std::runtime_error("null receive_any socket");
            Frame frame;
            if(sockets[i]->try_receive(frame)) return {i,std::move(frame)};
        }
        std::unique_lock<std::mutex> l(a.mu);a.cv.wait(l,[&]{return a.epoch!=epoch;});
    }
}
Sender::Sender(Socket & s) : socket_(s) {
    const char * enabled = std::getenv("ILLAMA_CLUSTER_SENDER_DIRECT");
    direct_ = s.ordered() && (!enabled || std::strcmp(enabled, "0") != 0);
    thread_ = std::thread([this] { run(); });
}
void Sender::run() {
    try {
        for (;;) {
            Job f;
            { std::unique_lock<std::mutex> l(mu_); cv_.wait(l, [&] { return stop_ || !queue_.empty(); });
              if (queue_.empty() && stop_) break;
              f = std::move(queue_.front()); queue_.pop_front(); busy_ = true; }
            if(f.prepare) f.data=f.prepare();
            socket_.send(f.kind, std::move(f.data));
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
    if (stop_) throw std::runtime_error("sender stopped");
    // The resumable session already has an ordered writer and replay budget.
    // Pending deferred work must still precede this frame.
    if (direct_ && queue_.empty() && !busy_) {
        socket_.send(kind, std::move(data));
        return;
    }
    const size_t charge=data.size()+24; bytes_ += charge; queue_.push_back({kind, std::move(data), {}, charge}); cv_.notify_all();
}
void Sender::send_deferred(Kind kind, size_t bytes, std::function<Bytes()> prepare) {
    if(bytes>max_frame) throw std::runtime_error("frame too large");
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l,[&]{return error_ || bytes_==0 || bytes_+bytes+24<=max_frame;});
    if(error_) std::rethrow_exception(error_);
    bytes_+=bytes+24; queue_.push_back({kind,{},std::move(prepare),bytes+24}); cv_.notify_all();
}
void Sender::drain() {
    std::unique_lock<std::mutex> l(mu_); cv_.wait(l, [&] { return error_ || (queue_.empty() && !busy_); });
    if (error_) std::rethrow_exception(error_);
}
void Sender::flush() {
    drain(); socket_.flush();
}
} // namespace
