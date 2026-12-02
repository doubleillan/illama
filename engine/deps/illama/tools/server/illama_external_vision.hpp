#pragma once
#include "illama_shared_ram.hpp"
#include <cmath>
inline void illama_external_vision(server_task & task,const llama_vocab * vocab,const std::string & prompt,const json & images,int width) {
    if(!images.is_array()||images.empty())throw std::runtime_error("invalid external image list");
    server_tokens tokens;tokens.has_mtmd=true;size_t cursor=0;
    for(const auto & image:images) {
        const auto marker=image.at("marker").get<std::string>();
        if(marker.rfind("illama-image-",0)!=0||marker.size()>96)throw std::runtime_error("invalid image marker");
        const auto pos=prompt.find(marker,cursor);
        if(pos==std::string::npos||prompt.find(marker,pos+marker.size())!=std::string::npos)throw std::runtime_error("image marker count differs");
        tokens.insert(common_tokenize(vocab,prompt.substr(cursor,pos-cursor),cursor==0,true));cursor=pos+marker.size();
        const auto data=illama_read_ram(image.at("name").get<std::string>(),image.at("bytes").get<size_t>());
        size_t at=0;
        auto get=[&](){if(data.size()-at<4)throw std::runtime_error("short image record");uint32_t v;std::memcpy(&v,data.data()+at,4);at+=4;return v;};
        if(get()!=0x3145564d||get()!=1||get()!=(uint32_t)width)throw std::runtime_error("external image width/version differs");
        const auto count=get();if(!count||count>4096)throw std::runtime_error("invalid image chunk count");
        for(uint32_t i=0;i<count;++i) {
            const auto type=get(),flags=get(),rows=get(),meta=get();
            if(flags>3||rows>65536||meta>16*1024*1024||meta>data.size()-at)throw std::runtime_error("invalid image chunk shape");
            mtmd::input_chunk_ptr chunk(mtmd_input_chunk_load(data.data()+at,meta));at+=meta;
            if(!chunk||type!=(uint32_t)mtmd_input_chunk_get_type(chunk.get()))throw std::runtime_error("invalid image chunk metadata");
            if(type==MTMD_INPUT_CHUNK_TYPE_TEXT) { if(rows)throw std::runtime_error("text chunk has image rows"); }
            else {
                if(type!=MTMD_INPUT_CHUNK_TYPE_IMAGE||!rows||rows!=mtmd_input_chunk_get_n_tokens(chunk.get())||(uint64_t)rows*width*4>data.size()-at)throw std::runtime_error("image row count differs");
                server_task::external_image value;value.mrope=(flags&1)!=0;value.non_causal=(flags&2)!=0;value.rows.resize((size_t)rows*width);
                std::memcpy(value.rows.data(),data.data()+at,value.rows.size()*4);at+=value.rows.size()*4;
                for(float f:value.rows)if(!std::isfinite(f))throw std::runtime_error("nonfinite external image embedding");
                task.external_images.emplace(tokens.size(),std::move(value));
            }
            tokens.push_back(chunk.get());
        }
        if(at!=data.size())throw std::runtime_error("trailing image record");
    }
    tokens.insert(common_tokenize(vocab,prompt.substr(cursor),false,true));task.tokens=std::move(tokens);
}
