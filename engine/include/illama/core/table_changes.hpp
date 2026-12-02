#pragma once
#include <cstddef>
namespace illama::core {
struct TableSpan { size_t first, end; };
inline TableSpan changed_bytes(const unsigned char* old, const unsigned char* now, size_t bytes, bool valid) {
    size_t a=0,b=bytes;
    if(valid){while(a<b && old[a]==now[a])++a;while(b>a && old[b-1]==now[b-1])--b;}
    return {a,b};
}
}
