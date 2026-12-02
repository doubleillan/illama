#pragma once

#include "moe_dense.hpp"

#include "illama_memory_image.hpp"

#include "illama_net.hpp"

#include "moe_checksum.hpp"

#include <filesystem>

#include <fstream>

#include <map>

#include <memory>

#include <sstream>

namespace illama::moe {

namespace net = ::illama::net;

struct ClusterPrefixMeta { std::string stamp; std::vector<int> history; int limit=0, predicted=-1; };

class ClusterPrefix {

    static void check(bool ok,const char * error){if(!ok)throw std::runtime_error(error);}

    static std::string layout(const MoeDense::StateRegion & r) {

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

    struct RamImage {

        std::string signature;ClusterPrefixMeta meta;

        std::vector<std::string> layouts;

        std::vector<net::Bytes> parts;

        uint64_t bytes=0,ram_size=0,vram_size=0,floor=0;

        mutable uint64_t used=0;

        std::unique_ptr<illama::cache::DeviceImage> device;

    };

    inline static std::map<std::string,std::shared_ptr<const RamImage>> ram;

    inline static uint64_t ram_bytes=0,clock=0;

    static bool ram_name(const std::string & name,std::string & key,uint64_t & limit,uint64_t & floor) {

        if(name.rfind("ar_",0)!=0&&name.rfind("av_",0)!=0&&name.rfind("at_",0)!=0)return false;

        auto a=name.find('_',3),b=name.find('_',a==std::string::npos?a:a+1);

        check(a!=std::string::npos&&b!=std::string::npos,"invalid RAM name");

        limit=std::stoull(name.substr(3,a-3));floor=std::stoull(name.substr(a+1,b-a-1));key=name.substr(b+1);

        check(limit<=uint64_t(INT64_MAX)&&key.size()<=100&&!key.empty()&&

            key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::string::npos,"invalid RAM key/budget");

        return true;

    }

    static uint64_t available() {

        size_t free=0,total=0;auto cpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

        if(cpu)ggml_backend_dev_memory(cpu,&free,&total);return free;

    }

public:

    static uint64_t ram_size(const std::string & name,const std::string & role) {

        std::string key;uint64_t limit=0,floor=0;if(!ram_name(name,key,limit,floor))return 0;

        auto it=ram.find(role+":"+key);return it==ram.end()?0:it->second->bytes;

    }

    static std::pair<uint64_t,uint64_t> memory_sizes(const std::string & name,const std::string & role) {

        std::string key;uint64_t limit=0,floor=0;if(!ram_name(name,key,limit,floor))return {};

        auto it=ram.find(role+":"+key);return it==ram.end()?std::pair<uint64_t,uint64_t>{}:std::make_pair(it->second->ram_size,it->second->vram_size);

    }

    static ClusterPrefixMeta memory_meta(const std::string& name,const std::string& role){

        std::string key;uint64_t limit=0,floor=0;if(!ram_name(name,key,limit,floor))return {};

        auto it=ram.find(role+":"+key);return it==ram.end()?ClusterPrefixMeta{}:it->second->meta;

    }

    struct Loaded {

        ClusterPrefixMeta meta;

        std::shared_ptr<const RamImage> memory;

        std::ifstream file;

        uint64_t payload=0;

        std::vector<MoeDense::StateRegion> regions;

    };

    static void save(MoeDense & dense,const std::string & signature,const std::string & role,

                     const std::string & root,const std::string & name,const ClusterPrefixMeta & meta,uint64_t configured_floor=0) {

        std::string key;uint64_t limit=0,floor=0;

        if(ram_name(name,key,limit,floor)) {

            floor=std::max(floor,configured_floor);const bool gpu=name.rfind("av_",0)==0;

            if(name.rfind("at_",0)==0)return;

            const auto owner=key.substr(0,std::min<size_t>(64,key.size()));key=role+":"+key;

            if(!limit){auto it=ram.find(key);if(it!=ram.end()){ram_bytes-=it->second->bytes;ram.erase(it);}return;}

            check(!meta.history.empty(),"cannot save an empty memory state");

            check(dense.snapshot((int)meta.history.size()),"memory snapshot failed");

            const auto regions=dense.state_regions(meta.history.size());

            uint64_t size=meta.history.size()*sizeof(int),held=0;

            for(const auto & [id,image]:ram)held+=image->ram_size;

            for(const auto & r:regions){check(r.bytes<=uint64_t(INT64_MAX)-size,"memory state too large");size+=r.bytes;}

            if(!gpu){check(held<=limit&&size<=limit-held,"RAM budget exceeded; previous image retained");illama::cache::admit_ram(size,floor);}

            auto next=std::make_shared<RamImage>();next->signature=signature;next->meta=meta;next->floor=floor;

            std::vector<size_t> sizes;for(const auto & r:regions){next->layouts.push_back(layout(r));sizes.push_back(r.bytes);}

            if(gpu){

                auto device=illama::cache::gpu_device();

                for(;;){auto data=std::make_unique<illama::cache::DeviceImage>();

                    if(data->allocate(sizes,device)){data->upload([&](size_t i,size_t at,void * dst,size_t n){const auto & r=regions[i];ggml_backend_tensor_get(r.t,dst,r.off+at,n);return true;},floor);

                        next->vram_size=data->bytes;next->device=std::move(data);break;}

                    auto oldest=ram.end();

                    for(auto it=ram.begin();it!=ram.end();++it)if(it->second->device&&it->first!=key&&

                        it->first.substr(it->first.find(':')+1,owner.size())!=owner&&(oldest==ram.end()||it->second->used<oldest->second->used))oldest=it;

                    check(oldest!=ram.end(),"Not enough VRAM; previous image retained");ram_bytes-=oldest->second->bytes;ram.erase(oldest);

                }

                next->ram_size=meta.history.size()*sizeof(int);

            } else {

                for(const auto & r:regions){next->parts.emplace_back(r.bytes);ggml_backend_tensor_get(r.t,next->parts.back().data(),r.off,r.bytes);}

                next->ram_size=size;

            }

            illama::cache::admit_ram(0,floor);next->bytes=next->ram_size+next->vram_size;next->used=++clock;

            auto it=ram.find(key);const uint64_t old=it==ram.end()?0:it->second->bytes,total=next->bytes;

            ram.insert_or_assign(key,std::move(next));ram_bytes=ram_bytes-old+total;return;

        }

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

    static std::unique_ptr<Loaded> validate(MoeDense & dense,const std::string & signature,const std::string & role,

                     const std::string & root,const std::string & name,int capacity) {

        auto out=std::make_unique<Loaded>();

        std::string key;uint64_t ram_limit=0,floor=0;

        if(ram_name(name,key,ram_limit,floor)) {

            auto it=ram.find(role+":"+key);check(it!=ram.end(),"RAM state not found");

            out->memory=it->second;out->meta=it->second->meta;

            check(out->memory->signature==signature,"RAM model/configuration mismatch");

            check(!out->meta.history.empty()&&out->meta.history.size()<=(size_t)capacity,"RAM context mismatch");

            out->regions=dense.state_regions(out->meta.history.size());

            check(out->regions.size()==(out->memory->device?out->memory->device->lengths.size():out->memory->parts.size()),"RAM regions mismatch");

            for(size_t i=0;i<out->regions.size();++i)check(layout(out->regions[i])==out->memory->layouts[i]&&out->regions[i].bytes==(out->memory->device?out->memory->device->lengths[i]:out->memory->parts[i].size()),"RAM layout mismatch");

            return out;

        }

        out->file.open(path(root,name,role),std::ios::binary);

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

    static void restore(MoeDense & dense,Loaded & loaded) {

        if(loaded.memory) {

            if(loaded.memory->device)loaded.memory->device->download([&](size_t i,size_t at,const void * src,size_t n){const auto & r=loaded.regions[i];ggml_backend_tensor_set(r.t,src,r.off+at,n);return true;},loaded.memory->floor);

            else for(size_t i=0;i<loaded.regions.size();++i){const auto & r=loaded.regions[i];ggml_backend_tensor_set(r.t,loaded.memory->parts[i].data(),r.off,r.bytes);}

            loaded.memory->used=++clock;dense.rearm((int)loaded.meta.history.size());check(dense.restore(),"RAM restore failed");

            dense.set_engram_history(0,(int)loaded.meta.history.size(),loaded.meta.history.data(),nullptr);return;

        }

        loaded.file.seekg((std::streamoff)loaded.payload);std::vector<uint8_t> buf(4<<20);

        for(auto & r:loaded.regions)for(size_t o=0;o<r.bytes;){size_t n=std::min(buf.size(),r.bytes-o);loaded.file.read((char*)buf.data(),n);check((bool)loaded.file,"prefix read failed during restore");ggml_backend_tensor_set(r.t,buf.data(),r.off+o,n);o+=n;}

        dense.rearm((int)loaded.meta.history.size());check(dense.restore(),"prefix state restore failed");

        dense.set_engram_history(0,(int)loaded.meta.history.size(),loaded.meta.history.data(),nullptr);

    }

};

}

