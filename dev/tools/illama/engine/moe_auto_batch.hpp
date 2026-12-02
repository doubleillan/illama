#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>
namespace illama::moe {
// Learn whole-prompt ms/token, with separate length/context buckets. A request
// keeps one batch boundary; no retry/replay of partially computed cache state.
class AutoBatch {
    struct Sample {int attempts=0,count=0;double mean=0;};
    std::map<int,std::map<int,Sample>> samples_;
    static int bucket(int n) {int b=0;while(n>1){n/=2;++b;}return b;}
public:
    static int key(int tokens,int position,bool fresh) {return bucket(tokens)*64+bucket(position+1)*2+(fresh?1:0);}
    int choose(int key,int maximum,int minimum,int tokens,int memory_cap) {
        const int cap=std::max(1,std::min({maximum,memory_cap,tokens}));
        minimum=std::min(minimum,cap);
        if(tokens<2*minimum)return cap;
        std::vector<int> choices;
        for(int n=cap;;n=std::max(minimum,n/2)) {choices.push_back(n);if(n==minimum)break;}
        // Discard the first (allocation/graph warmup) observation, then require
        // two observations before exploiting a candidate. Measurements are
        // reused only for similar input length and existing context position.
        auto & group=samples_[key];
        for(int n:choices)if(group[n].count<2)return n;
        return *std::min_element(choices.begin(),choices.end(),[&](int a,int b){return group[a].mean<group[b].mean;});
    }
    void observe(int key,int batch,int tokens,double ms) {
        if(tokens<=0 || !std::isfinite(ms) || ms<=0)return;
        auto & sample=samples_[key][batch];if(++sample.attempts==1)return;double cost=ms/tokens;
        sample.mean=sample.count?0.75*sample.mean+0.25*cost:cost;++sample.count;
    }
};
}
