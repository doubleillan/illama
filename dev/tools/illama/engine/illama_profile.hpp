#pragma once
// Opt-in host wall-clock diagnostics. Never adds a GPU synchronization.
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <string>
#include <filesystem>
namespace illama_profile {
inline bool enabled(){
    static thread_local auto checked=std::chrono::steady_clock::time_point{};
    static thread_local bool on=false;
    const auto now=std::chrono::steady_clock::now();
    if(now-checked>=std::chrono::seconds(1)){
        checked=now;
        if(const char* path=std::getenv("ILLAMA_PROFILE_FLAG")){
            std::error_code ec;on=std::filesystem::exists(std::filesystem::u8path(path),ec);
        }else{const char* p=std::getenv("ILLAMA_PROFILE");on=p && std::string(p)=="1";}
    }return on;
}
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Record;
inline thread_local Record* active=nullptr;
struct Record {
    bool on=enabled(); Record* previous=nullptr; const char* kind;const char* role;int pos,n;
    Clock::time_point began;std::map<std::string,double> fields;
    Record(const char* k,const char* r,int p,int count):kind(k),role(r),pos(p),n(count){if(on){previous=active;active=this;began=Clock::now();}}
    void add(const char* name,double value){if(on)fields[name]+=value;}
    ~Record(){if(!on)return;active=previous;
        const auto epoch=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::string out="{\"event\":\"bottleneck\",\"schema\":1,\"clock\":\"host-wall\",\"kind\":\""+std::string(kind)+"\",\"role\":\""+role+"\",\"epoch_ms\":"+std::to_string(epoch)+",\"position\":"+std::to_string(pos)+",\"columns\":"+std::to_string(n)+",\"total_ms\":"+std::to_string(elapsed(began));
        for(const auto& f:fields)out+=",\""+f.first+"\":"+std::to_string(f.second);
        out+="}\n";std::fwrite(out.data(),1,out.size(),stderr);
    }
};
template<class F> auto timed(const char* name,F&& fn)->decltype(fn()){
    if(!active || !active->on)return fn();
    const auto t=Clock::now();
    struct Finish {Record* record;const char* name;Clock::time_point t;~Finish(){record->add(name,elapsed(t));}} finish{active,name,t};
    return fn();
}
}
