#pragma once
#include "illama_net.hpp"
#include <map>
#include <set>

namespace illama::net {

constexpr const char * kRouteProtocol="illama-route/1";

class RouteQueue {
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Frame> frames_;
    size_t bytes_=0,limit_;
    bool claimed_[2]={false,false};
    bool closed_=false;
    std::string error_;
    uint64_t sent_=0,received_=0;
public:
    const std::string schema;
    const bool fan_in;
    explicit RouteQueue(std::string descriptor,size_t limit=16ull<<20):limit_(limit),schema(std::move(descriptor)),fan_in(schema.rfind("stage-kv/1|",0)==0 || schema.rfind("stage-kv/2|",0)==0) {}
    void claim(bool consumer) {
        std::lock_guard<std::mutex> l(mu_);
        if(closed_ || (claimed_[consumer] && (consumer || !fan_in))) throw std::runtime_error("route endpoint is closed or already connected");
        claimed_[consumer]=true;
    }
    void push(Frame f) {
        if(f.data.size()>max_frame) throw std::runtime_error("route frame exceeds limit");
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l,[&]{return closed_||bytes_==0||bytes_+f.data.size()<=limit_;});
        if(closed_) throw std::runtime_error(error_.empty()?"route closed":error_);
        bytes_+=f.data.size();++sent_;
        const bool done=f.kind==Kind::Quit;
        frames_.push_back(std::move(f));
        if(done) closed_=true;
        cv_.notify_all();
    }
    Frame pop() {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l,[&]{return closed_||!frames_.empty();});
        if(!error_.empty()) throw std::runtime_error(error_);
        if(frames_.empty()) throw std::runtime_error("route closed without a terminal frame");
        auto f=std::move(frames_.front());frames_.pop_front();bytes_-=f.data.size();++received_;
        cv_.notify_all();return f;
    }
    void cancel(const std::string & message) {
        std::lock_guard<std::mutex> l(mu_);
        closed_=true;error_=message;frames_.clear();bytes_=0;cv_.notify_all();
    }
    std::pair<uint64_t,uint64_t> counts() {
        std::lock_guard<std::mutex> l(mu_);return {sent_,received_};
    }
};

class RouteRegistry {
    std::mutex mu_;
    std::map<std::string,std::shared_ptr<RouteQueue>> routes_;
    std::set<Socket*> peers_;
    bool stopped_=false;
    class Peer {
        RouteRegistry & owner_;
        Socket & socket_;
    public:
        Peer(RouteRegistry & owner,Socket & socket):owner_(owner),socket_(socket) {
            std::lock_guard<std::mutex> l(owner_.mu_);
            if(owner_.stopped_) throw std::runtime_error("route host stopped");
            owner_.peers_.insert(&socket_);
        }
        ~Peer() {std::lock_guard<std::mutex> l(owner_.mu_);owner_.peers_.erase(&socket_);}
    };
public:
    ~RouteRegistry() {stop();}
    void stop() {
        std::lock_guard<std::mutex> l(mu_);
        stopped_=true;
        for(auto & entry:routes_) entry.second->cancel("route host stopped");
        for(auto * peer:peers_) peer->interrupt();
    }
    std::shared_ptr<RouteQueue> open(const std::string & channel,const std::string & schema,bool consumer) {
        if(channel.size()!=32 || channel.find_first_not_of("0123456789abcdef")!=std::string::npos || schema.size()>4096)
            throw std::runtime_error("invalid route identity or schema");
        std::lock_guard<std::mutex> l(mu_);
        if(stopped_) throw std::runtime_error("route host stopped");
        auto it=routes_.find(channel);
        if(it==routes_.end()) {
            if(routes_.size()>=512) throw std::runtime_error("route count limit reached");
            it=routes_.emplace(channel,std::make_shared<RouteQueue>(schema)).first;
        }
        if(it->second->schema!=schema) throw std::runtime_error("route schema mismatch");
        it->second->claim(consumer);return it->second;
    }
    static bool is_route(const Frame & h) {
        if(h.kind!=Kind::Hello) return false;
        size_t at=0;get_string(h.data,at);return get_string(h.data,at)==kRouteProtocol;
    }
    void serve(Socket & peer,const Frame & hello,const std::string & expected_key) {
        Peer guard(*this,peer);
        size_t at=0;
        const auto key=get_string(hello.data,at),version=get_string(hello.data,at);
        size_t diff=key.size()^expected_key.size();
        for(size_t i=0;i<std::max(key.size(),expected_key.size());++i)
            diff|=(i<key.size()?(uint8_t)key[i]:0)^(i<expected_key.size()?(uint8_t)expected_key[i]:0);
        if(diff || version!=kRouteProtocol) throw std::runtime_error("route authentication or protocol rejected");
        const auto channel=get_string(hello.data,at),schema=get_string(hello.data,at);
        const auto role=get(hello.data,at);end(hello.data,at);
        if(role>1) throw std::runtime_error("invalid route role");
        auto q=open(channel,schema,role==1);
        peer.send(Kind::Ready,{});
        try {
            if(role==1) {
                for(;;) {
                    auto f=q->pop();const bool done=f.kind==Kind::Quit;
                    peer.send(f.kind,std::move(f.data));
                    if(done) {peer.flush();break;}
                }
            } else {
                for(;;) {
                    auto f=peer.receive();
                    if(f.kind!=Kind::Result && f.kind!=Kind::Patch && f.kind!=Kind::KvRows && f.kind!=Kind::Handoff && f.kind!=Kind::Quit)
                        throw std::runtime_error("unexpected routed frame");
                    const bool done=f.kind==Kind::Quit;
                    if(!done || !q->fan_in) q->push(std::move(f));
                    if(done) {peer.flush();break;}
                }
            }
        } catch(const std::exception & e) {q->cancel(e.what());throw;}
    }
};

inline Socket connect_route(const std::string & host,int port,int timeout,const std::string & key,
                            const std::string & channel,const std::string & schema,bool consumer) {
    auto s=Socket::resumable_connect(host,port,timeout,key);
    Bytes h;put_string(h,key);put_string(h,kRouteProtocol);put_string(h,channel);put_string(h,schema);put(h,consumer?1:0);
    s.send(Kind::Hello,std::move(h));
    auto ready=s.receive();
    if(ready.kind!=Kind::Ready || !ready.data.empty()) throw std::runtime_error("route handshake failed");
    return s;
}
} // namespace illama::net
