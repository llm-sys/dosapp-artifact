// Exact causal Top-2048 on the seed prefix, reading the GEMM row stride
// directly. Output order is ascending key ID, including cutoff ties.
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <pybind11/pybind11.h>

namespace prefix_rank {
constexpr int K = 2048, T = 256;
constexpr unsigned Full = 0xffffffffu;
__device__ unsigned order(float x) {
    unsigned u = __float_as_uint(x);
    return (u >> 31) ? ~u : u ^ 0x80000000u;
}

// FlashInfer's deterministic ragged collector assigns equal scores to
// increasing thread IDs, then to increasing columns of the same thread.
__device__ int tie(int key) { return (key % 1024) * 16 + key / 1024; }

struct Block {
    int hist[256], partial[8], digit, count, needed, edge;
    unsigned values[256], words[384];
    int ids[256], winners[K];
};

__device__ __forceinline__ int prefix(int n, int* totals) {
    int t = threadIdx.x, x = n;
    #pragma unroll
    for (int d=1; d<32; d*=2) {
        int y = __shfl_up_sync(Full, x, d);
        if ((t&31)>=d) x+=y;
    }
    const int total = __reduce_add_sync(Full, n);
    if ((t&31)==0) totals[t/32] = total;
    __syncthreads();
    #pragma unroll
    for (int w=0;w<7;++w) if (w<t/32) x+=totals[w];
    __syncthreads();
    return x-n;
}

__device__ __forceinline__ void cut(Block& s, int rank) {
    __syncthreads();
    int b=255-threadIdx.x, f=s.hist[b];
    int above=prefix(f,s.partial);
    s.hist[b]=0;
    if (above<rank && rank<=above+f) {
        s.digit=b; s.count=f; s.needed=rank-above;
    }
    __syncthreads();
}

// Convert four 0/1 bytes to a nibble in column order. The four
// partial byte sums never exceed 15 and cannot carry into another byte.
__device__ __forceinline__ unsigned nibble(unsigned bytes) {
    return ((bytes * 0x01020408u) >> 24) & 15u;
}

// One monotone bucket pass normally leaves fewer than a warp of ties.
// Large or degenerate buckets resolve by an exact radix pass.
template<int Items>
__device__ __forceinline__ void select(const float* row, int n, int* out, Block& s) {
    int t=threadIdx.x, lane=t&31;
    float x[Items], lo=INFINITY, hi=-INFINITY;
    bool finite=true;
    s.hist[t]=0;
    if (!t) s.edge=0;
    #pragma unroll
    for(int j=0;j<Items;++j) {
        int k=t+j*T;
        x[j]=k<n ? row[k] : 0;
        finite &= isfinite(x[j]);
        lo=fminf(lo,x[j]); hi=fmaxf(hi,x[j]);
    }
    unsigned l=__reduce_min_sync(Full,order(lo)),h=__reduce_max_sync(Full,order(hi));
    if(!lane) {s.values[t/32]=l; s.values[8+t/32]=h;}
    const int all_finite=__syncthreads_and(finite);
    l=__reduce_min_sync(Full,s.values[lane%8]);
    h=__reduce_max_sync(Full,s.values[8+lane%8]);
    auto score=[](unsigned u){return __uint_as_float((u>>31)?u^0x80000000u:~u);};
    lo=score(l);hi=score(h);
    float scale=255.f/fmaxf(hi-lo,1e-20f);
    // Mixed NaNs can disappear from min/max. Keep the whole row on
    // ordered integer keys when a floating-point bucket is undefined.
    bool numeric=all_finite && isfinite(hi-lo);
    __syncthreads();
    unsigned bins[Items / 4] = {};
    #pragma unroll
    for(int j=0;j<Items;++j) {
        int k=t+j*T;
        int b=numeric ? min(255,int((x[j]-lo)*scale)) : int(order(x[j])>>24);
        bins[j/4] |= unsigned(b) << (8 * (j%4));
        if(k<n) atomicAdd(&s.hist[b],1);
    }
    cut(s,K);
    unsigned long long take=0;
    if(s.count<=256) {
        const unsigned pivot = 0x01010101u * unsigned(s.digit);
        unsigned long long edge = 0;
        #pragma unroll
        for(int i=0;i<Items/4;++i) {
            const unsigned gt = __vsetltu4(pivot, bins[i]);
            const unsigned ge = __vsetleu4(pivot, bins[i]);
            take |= static_cast<unsigned long long>(nibble(gt)) << (4*i);
            edge |= static_cast<unsigned long long>(nibble(gt ^ ge)) << (4*i);
        }
        const int valid = (n + T - 1 - t) / T;
        const unsigned long long live = (1ull << valid) - 1;
        take &= live;
        edge &= live;
        // Reserve and gather only boundary IDs. No dynamic register
        // indexing of the original 16/32/48 score vector is needed.
        while(edge) {
            const int col = __ffsll(edge) - 1;
            edge &= edge - 1;
            const int at = atomicAdd(&s.edge, 1);
            s.ids[at] = t + col*T;
        }
    } else {
        unsigned mask=0, high=0;
        int need=K;
        for(int shift=24;shift>=0;shift-=8) {
            #pragma unroll
            for(int j=0;j<Items;++j) {
                unsigned u=t+j*T<n ? order(row[t+j*T]) : 0u;
                if(t+j*T<n && (u&mask)==high)atomicAdd(s.hist+((u>>shift)&255),1);
            }
            cut(s,need);
            need=s.needed; high|=unsigned(s.digit)<<shift;mask|=255u<<shift;
        }
        for(int i=0;i<4;++i) {
            int hits=0;
            #pragma unroll
            for(int j=0;j<Items/4;++j) {
                int p=4*j+i;
                if(t+p*T<n && order(row[t+p*T])==high) ++hits;
            }
            int start=prefix(hits,s.partial);
            int sum=s.partial[0];
            #pragma unroll
            for(int w=1;w<8;++w)sum+=s.partial[w];
            __syncthreads();
            #pragma unroll
            for(int j=0;j<Items/4;++j) {
                int p=4*j+i;
                unsigned u=t+p*T<n ? order(row[t+p*T]) : 0u;
                if(t+p*T<n && (u>high || (u==high && start++<need)))take |= 1ull<<p;
            }
            need-=sum;
        }
    }
    #pragma unroll
    for(int j=0;j<Items;++j){
        unsigned word=__ballot_sync(Full,(take>>j)&1);
        if(!lane)s.words[j*8+t/32]=word;
    }
    __syncthreads();
    if(t<s.edge) s.values[t]=order(row[s.ids[t]]);
    __syncthreads();
    if(t<s.edge) {
        unsigned u=s.values[t];int k=s.ids[t],rank=0;
        const int tk=tie(k);
        #pragma unroll 4
        for(int j=0;j<s.edge;++j)
            rank+=(s.values[j]>u || (s.values[j]==u && tie(s.ids[j])<tk));
        if(rank<s.needed)atomicOr(s.words+k/32,1u<<(k%32));
    }
    __syncthreads();
    unsigned a=t<Items*4 ? s.words[2*t] : 0;
    unsigned b=t<Items*4 ? s.words[2*t+1] : 0;
    int pos=prefix(__popc(a)+__popc(b),s.partial);
    for(;a;a&=a-1)s.winners[pos++]=t*64+__ffs(a)-1;
    for(;b;b&=b-1)s.winners[pos++]=t*64+32+__ffs(b)-1;
    __syncthreads();
    #pragma unroll
    for(int i=t;i<K;i+=T)out[i]=s.winners[i];
}

__global__ __launch_bounds__(T,4)
void prefix_topk(const float* input,int pitch,const int* ends,int* output,int keys) {
    __shared__ Block s;
    int r=gridDim.x-1-blockIdx.x, n=min(keys,ends[r]);
    int* out=output+r*K;
    if(n<=K) {
        for(int i=threadIdx.x;i<K;i+=T) out[i]=i<n?i:-1;
        return;
    }
    auto values=input+int64_t(r)*pitch;
    if(n<=4096)select<16>(values,n,out,s);
    else if(n<=8192)select<32>(values,n,out,s);
    else select<48>(values,n,out,s);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("run",[](uintptr_t scores,int pitch,uintptr_t lengths,uintptr_t out,int rows,int keys,uintptr_t stream) {
        prefix_rank::prefix_topk<<<rows,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const float*>(scores),pitch,reinterpret_cast<const int*>(lengths),
            reinterpret_cast<int*>(out),keys);
        cudaError_t status=cudaGetLastError();
        if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    });
}
