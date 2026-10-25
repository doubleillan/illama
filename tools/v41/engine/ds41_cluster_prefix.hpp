#pragma once
#include "ds41_dense.hpp"
#include "ds41_net.hpp"
#include "ds41_checksum.hpp"
#include <filesystem>
#include <fstream>
namespace strata::v41 {
struct ClusterPrefixMeta { std::string stamp; std::vector<int> history; int limit=0, predicted=-1; };
class ClusterPrefix {
    static void check(bool ok,const char * error){if(!ok)throw std::runtime_error(error);}
    static std::string layout(const Ds41Dense::StateRegion & r) {
        std::string s=std::to_string(r.t->type);
        for(int i=0;i<4;++i)s+=":"+std::to_string(r.t->ne[i])+":"+std::to_string(r.t->nb[i]);
        return s; // graph-generated leaf names are deliberately excluded
    }
    static std::filesystem::path path(const std::string & root,const std::string & name,const std::string & role) {
        check(!root.empty(),"set --prefix-dir before saving/loading a selected prefix");
        check(!name.empty() && name.size()<=80 && name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::string::npos,"prefix name: use 1..80 letters, digits, _ or -");
        std::string upper=name;for(char & c:upper)if(c>='a' && c<='z')c-=32;
        check(upper!="CON" && upper!="PRN" && upper!="AUX" && upper!="NUL" &&
              !(upper.size()==4 && (upper.substr(0,3)=="COM" || upper.substr(0,3)=="LPT") && upper[3]>='1' && upper[3]<='9'),"reserved Windows prefix name");
        return std::filesystem::u8path(root)/(name+"."+role+".dsp");
    }
public:
    struct Loaded {
        ClusterPrefixMeta meta;
        std::ifstream file;
        uint64_t payload=0;
        std::vector<Ds41Dense::StateRegion> regions;
    };
    static void save(Ds41Dense & dense,const std::string & signature,const std::string & role,
                     const std::string & root,const std::string & name,const ClusterPrefixMeta & meta) {
        const auto dest=path(root,name,role), tmp=std::filesystem::path(dest.wstring()+L".partial");
        check(!std::filesystem::exists(dest) && !std::filesystem::exists(tmp),"prefix name already exists (choose a new name)");
        check(!meta.history.empty(),"cannot save an empty conversation");
        std::filesystem::create_directories(dest.parent_path());
        check(dense.snapshot((int)meta.history.size()),"prefix snapshot failed");
        const auto regions=dense.state_regions(meta.history.size());
        net::Bytes h;net::put_string(h,signature);net::put_string(h,role);net::put_string(h,meta.stamp);
        net::put(h,meta.limit);net::put(h,meta.predicted);net::put(h,meta.history.size());
        for(int t:meta.history)net::put(h,t);
        net::put(h,regions.size());
        for(auto & r:regions){net::put_string(h,layout(r));net::put(h,r.off);net::put(h,r.bytes);}
        std::ofstream f(tmp,std::ios::binary);check((bool)f,"cannot create selected prefix file");ClusterSHA256 sha;
        auto write=[&](const void * b,size_t n){f.write((const char*)b,(std::streamsize)n);check((bool)f,"prefix write failed");sha.update(b,n);};
        write("DS41PFX2",8);net::Bytes n;net::put(n,h.size());write(n.data(),n.size());write(h.data(),h.size());
        std::vector<uint8_t> buf(4<<20);
        for(auto & r:regions)for(size_t o=0;o<r.bytes;){size_t k=std::min(buf.size(),r.bytes-o);ggml_backend_tensor_get(r.t,buf.data(),r.off+o,k);write(buf.data(),k);o+=k;}
        const auto sum=sha.finish();f.write((const char*)sum.data(),sum.size());f.flush();check((bool)f,"prefix checksum write failed");f.close();
        // Never overwrite a previously selected prefix. A partial file is kept on
        // failure for diagnosis and is never considered a valid checkpoint.
        check(!std::filesystem::exists(dest),"prefix appeared while saving");std::filesystem::rename(tmp,dest);
    }
    static std::unique_ptr<Loaded> validate(Ds41Dense & dense,const std::string & signature,const std::string & role,
                     const std::string & root,const std::string & name,int capacity) {
        auto out=std::make_unique<Loaded>();out->file.open(path(root,name,role),std::ios::binary);
        check((bool)out->file,"selected prefix file not found");ClusterSHA256 sha;
        auto read=[&](void * b,size_t n){out->file.read((char*)b,(std::streamsize)n);check((bool)out->file,"truncated prefix file");sha.update(b,n);};
        char magic[8];read(magic,8);check(std::memcmp(magic,"DS41PFX2",8)==0,"prefix format mismatch");
        net::Bytes size(8);read(size.data(),8);size_t at=0;auto len=net::get(size,at);
        check(len<=16<<20,"prefix header too large");net::Bytes h((size_t)len);read(h.data(),h.size());at=0;
        check(net::get_string(h,at)==signature && net::get_string(h,at)==role,"prefix model/configuration/stage mismatch");
        auto & m=out->meta;m.stamp=net::get_string(h,at);check(m.stamp.size()==32,"invalid prefix identity");
        auto limit=net::get(h,at),pred=net::get(h,at),count=net::get(h,at);
        check(count>=1 && count<=(uint64_t)capacity && limit>=count && limit<=(uint64_t)capacity && pred<(uint64_t)dense.geom().vocab,"prefix position/limit/token invalid");
        m.limit=(int)limit;m.predicted=(int)pred;m.history.resize((size_t)count);
        for(int & t:m.history){auto v=net::get(h,at);check(v<(uint64_t)dense.geom().vocab,"invalid prefix history");t=(int)v;}
        out->regions=dense.state_regions(count);check(net::get(h,at)==out->regions.size(),"prefix region count mismatch");
        for(auto & r:out->regions){const auto name=net::get_string(h,at);const auto off=net::get(h,at),bytes=net::get(h,at);
            check(name==layout(r)&&off==r.off&&bytes==r.bytes,"prefix layout mismatch");}
        net::end(h,at);out->payload=16+len;
        std::vector<uint8_t> buf(4<<20);
        for(auto & r:out->regions)for(size_t o=0;o<r.bytes;){size_t n=std::min(buf.size(),r.bytes-o);read(buf.data(),n);o+=n;}
        std::array<uint8_t,32> expected;out->file.read((char*)expected.data(),expected.size());
        check((bool)out->file && sha.finish()==expected,"prefix SHA-256 mismatch");
        check(out->file.peek()==std::char_traits<char>::eof(),"trailing prefix data");out->file.clear();
        return out;
    }
    static void restore(Ds41Dense & dense,Loaded & loaded) {
        loaded.file.seekg((std::streamoff)loaded.payload);std::vector<uint8_t> buf(4<<20);
        for(auto & r:loaded.regions)for(size_t o=0;o<r.bytes;){size_t n=std::min(buf.size(),r.bytes-o);loaded.file.read((char*)buf.data(),n);check((bool)loaded.file,"prefix read failed during restore");ggml_backend_tensor_set(r.t,buf.data(),r.off+o,n);o+=n;}
        dense.rearm((int)loaded.meta.history.size());check(dense.restore(),"prefix state restore failed");
        dense.set_engram_history(0,(int)loaded.meta.history.size(),loaded.meta.history.data(),nullptr);
    }
};
}
