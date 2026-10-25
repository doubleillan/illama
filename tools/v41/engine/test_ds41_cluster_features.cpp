#include "ds41_row_cache.hpp"
#include "ds41_ioring.hpp"
#include "ds41_checksum.hpp"
#include "ds41_engram.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <thread>
using namespace strata::v41;
void check(bool ok,const char * message){if(!ok)throw std::runtime_error(message);}
std::string hex(const std::array<uint8_t,32> & bytes){std::ostringstream s;for(auto b:bytes)s<<std::hex<<std::setfill('0')<<std::setw(2)<<(int)b;return s.str();}
int main(int argc,char ** argv) {try {
    check(argc==2,"supply a test output directory");auto dir=std::filesystem::u8path(argv[1]);std::filesystem::create_directories(dir);
    ClusterSHA256 sha;sha.update("a",1);sha.update("bc",2);
    check(hex(sha.finish())=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","SHA-256 known vector");
    ClusterSHA256 longsha;std::string chunk(1000,'a');for(int i=0;i<1000;++i)longsha.update(chunk.data(),chunk.size());
    check(hex(longsha.finish())=="cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0","SHA-256 million-byte vector");
    Ds41RowCache cache(16384,2048);check(cache.bytes()<=16384,"cache budget exceeded");std::vector<uint8_t> row(2048,17), copy(2048);
    for(int i=0;i<200;++i){cache.get(1,copy.data());cache.insert(1,row.data(),2048,nullptr,0);}
    for(int i=2;i<1000;++i){cache.get(i,copy.data());cache.insert(i,row.data(),2048,nullptr,0);}
    check(cache.get(1,copy.data()) && copy==row,"hot entry lost to one-time scan");
    row.assign(2048,29);for(int i=0;i<30000;++i){cache.get(99,copy.data());cache.insert(99,row.data(),2048,nullptr,0);}
    check(cache.get(99,copy.data()) && copy==row,"cache failed to adapt");
    auto file=dir/"io.bin";std::vector<uint8_t> source(32768);for(size_t i=0;i<source.size();++i)source[i]=(uint8_t)(i*17+3);
    {std::ofstream out(file,std::ios::binary);out.write((char*)source.data(),source.size());}
    int fd=ds41_sys::open(file.string().c_str(),O_RDONLY);check(fd>=0,"open I/O fixture");
    Ds41ReadRing ring;bool ring_available=ring.available();
    if(ring_available) {
        std::array<std::array<uint8_t,256>,32> buffers;std::vector<Ds41ReadRequest> jobs;
        for(int i=0;i<32;++i)jobs.push_back({fd,buffers[i].data(),256,(uint64_t)i*731});
        check(ring.read(jobs),"I/O ring normal read");
        for(int i=0;i<32;++i)check(std::memcmp(buffers[i].data(),source.data()+i*731,256)==0,"I/O ring wrong output");
        jobs[3].offset=source.size()-100;check(!ring.read(jobs),"I/O ring accepted short read");jobs[3].offset=3*731;
        check(ring.read(jobs),"I/O ring failed after short read");
    }
    ds41_sys::close(fd);
    Ds41Geometry g;g.vocab=1024;g.engram_layers={1};g.engram_dim=256;g.engram_heads=2;g.engram_ngram=3;g.engram_pad=0;
    g.engram_primes={4093,4091,4079,4073};g.engram_rows={16336};g.engram_mult={17,31,71};g.engram_token_map.resize(1024);
    for(int i=0;i<1024;++i)g.engram_token_map[i]=i;
    const uint64_t nw=16336*256,ns=16336*8;
    std::ostringstream h;h<<"{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[16336,256],\"data_offsets\":[0,"<<nw<<"]},\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[16336,8],\"data_offsets\":["<<nw<<","<<nw+ns<<"]}}";
    auto header=h.str();{std::ofstream out(dir/"table.safetensors",std::ios::binary);uint64_t len=header.size();out.write((char*)&len,8);out.write(header.data(),header.size());std::vector<uint8_t> data(nw);for(size_t i=0;i<nw;++i)data[i]=(uint8_t)(1+i%100);out.write((char*)data.data(),data.size());data.assign(ns,127);out.write((char*)data.data(),data.size());}
    {std::ofstream out(dir/"model.safetensors.index.json");out<<"{\"weight_map\":{\"layers.1.engram.embed.weight\":\"table.safetensors\",\"layers.1.engram.embed.scale\":\"table.safetensors\"}}";}
    ds41_sys::setenv("STRATA_ENGRAM_CACHE_POLICY","adaptive",1);ds41_sys::setenv("STRATA_ENGRAM_CACHE_MIB","1",1);ds41_sys::setenv("STRATA_ENGRAM_IO","ring",1);
    Ds41Engram e;std::string error;check(e.open(g,{dir.string()},4,error),error.c_str());
    uint32_t seed=29;for(int i=0;i<4096;++i){seed=seed*1664525+1013904223;e.set_token(i,(seed>>8)%1024);}
    for(int pos:{0,127,500,1000,2000,3000,0,127}) {
        std::vector<std::vector<float>> actual,expected;
        auto batch=e.start(pos,128,actual,error);check((bool)batch,error.c_str());
        check(e.rows_reference(pos,128,expected,error),error.c_str());check(e.wait(batch,error),error.c_str());
        check(actual==expected,"adaptive async Engram differs from reference");
    }
    check(e.cache_hits()>0 && e.cache_misses()>0,"Engram cache not exercised");
    std::cout<<"{\"sha256_vectors\":2,\"adaptive_cache\":true,\"ioring_available\":"<<(ring_available?"true":"false")<<",\"ioring_short_read_recovery\":"<<(ring_available?"true":"false")<<",\"engram_reference_equal\":true,\"engram_hits\":"<<e.cache_hits()<<",\"engram_misses\":"<<e.cache_misses()<<"}\n";
    return 0;
}catch(const std::exception & e){std::cerr<<e.what()<<"\n";return 1;}}
