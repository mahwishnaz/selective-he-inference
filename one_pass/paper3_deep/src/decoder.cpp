// Fixed-point replay of an acyclic bank. Input and output scaled by 2^24.
// Every inner sum has <= 128 terms of (<2^56)*(<2^56), using signed __int128.
#include <cstdint>
#include <algorithm>
#include <limits>
using I=int64_t; using W=__int128;
static inline bool outside(W x) {return x>=((W)1<<56) || x<=-((W)1<<56);}
extern "C" int eval_deep(int n,int anchors,int leaves,int nodes,int pairs,int m,int shift,
    const I* y,const int32_t* P,const I* guard,const I* T,I* scores){
    if(n<1||anchors<1||anchors>1024||nodes<1||nodes>128||leaves!=nodes+pairs||pairs<1||pairs>128||m<1||m>64||shift<1||shift>30)return 1;
    for(int i=0;i<n*m;i++)if(outside(y[i]))return 2;
    for(int i=0;i<anchors*leaves*nodes;i++)if(outside(T[i])||T[i]<0)return 3;
    for(int i=0;i<n;i++){
        I val[128]={}; I* dest=scores+i*pairs;
        for(int j=0;j<pairs;j++)dest[j]=std::numeric_limits<I>::min();
        for(int a=0;a<anchors;a++){
            for(int u=0;u<leaves;u++){
                const int ix=a*leaves+u;
                W base=0;
                for(int k=0;k<m;k++)base+=(W)y[i*m+k]*P[ix*m+k];
                W correction=0;
                for(int k=0;k<std::min(u,nodes);k++)correction+=(W)T[ix*nodes+k]*val[k];
                // C++20 arithmetic right shift rounds towards negative infinity.
                W low=(base>>shift)-guard[ix]+(correction>>24);
                if(outside(low))return 4;
                if(u<nodes)val[u]=std::min<I>(0,(I)low);
                else dest[u-nodes]=std::max<I>(dest[u-nodes],(I)low);
            }
        }
    }
    return 0;
}
