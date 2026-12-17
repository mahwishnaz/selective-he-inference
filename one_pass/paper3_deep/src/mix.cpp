#include <algorithm>
#include <limits>
#include <vector>
#include <cstdint>
using I=int64_t; using W=__int128;
static inline bool outside(W x) {return x>=((W)1<<56) || x<=-((W)1<<56);}
// Share the best lower bound for each sign of each internal preactivation.
extern "C" int eval_mix(int n,int a,int h,int nodes,int pairs,int m,int shift,
    const I* y,const int32_t* P,const I* guard,const I* T,const uint8_t* S,I* scores){
    int leaves=nodes+pairs;
    if(n<1||h<1||h>128||nodes<1||nodes>128||nodes%h||pairs<1||pairs>128||m<1||m>64||shift<1||shift>30||a<1||a>1024)return 1;
    for(int i=0;i<n*m;i++)if(outside(y[i]))return 2;
    for(int i=0;i<a*leaves*nodes;i++)if(outside(T[i])||T[i]<0)return 3;
    for(int i=0;i<a*nodes;i++)if(S[i]>1)return 5;
    std::vector<I> val(a*nodes);
    for(int i=0;i<n;i++){
        I* dest=scores+i*pairs;
        for(int j=0;j<pairs;j++)dest[j]=std::numeric_limits<I>::min();
        for(int start=0;start<=nodes;start+=h){
            int count=(start==nodes?pairs:h);
            I best[256];std::fill(best,best+2*h,std::numeric_limits<I>::min());
            for(int b=0;b<a;b++){
                for(int t=0;t<count;t++){
                    const int ix=b*leaves+start+t;
                    W base=0,correction=0;
                    for(int k=0;k<m;k++)base+=(W)y[i*m+k]*P[ix*m+k];
                    for(int k=0;k<start;k++)correction+=(W)T[ix*nodes+k]*val[b*nodes+k];
                    W low=(base>>shift)-guard[ix]+(correction>>24);
                    if(outside(low))return 4;
                    if(start<nodes){
                        int j=2*t+S[b*nodes+start+t];
                        best[j]=std::max<I>(best[j],std::min<I>(0,(I)low));
                    }else dest[t]=std::max<I>(dest[t],(I)low);
                }
            }
            if(start<nodes)for(int b=0;b<a;b++)for(int t=0;t<h;t++)
                val[b*nodes+start+t]=best[2*t+S[b*nodes+start+t]];
        }
    }
    return 0;
}
