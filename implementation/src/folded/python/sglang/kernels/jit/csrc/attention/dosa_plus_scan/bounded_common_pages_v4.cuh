#pragma once
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
// ID-only page128 pool. Each successful new page owns exactly one H32 task.
namespace dosa_next_bounded_common_pages {

// Explicit per-invocation cap; original 12288 and ablation 16384 only.
// Record storage is reserved by the caller for 2048 + 5 * query_cap.

struct CapArgs {
 unsigned* words;
 const int* live;
 int* attempted;
 int* error;
 int rows,word_count,capacity,seed,query_cap;
};

__device__ __forceinline__ unsigned cap_live_word(
    const CapArgs&a,const unsigned*row,int word,int count,int nk) {
 if(word>=count)return 0u;
 unsigned bits=row[int64_t(word)*4];
 const int remaining=nk-a.seed-word*32;
 // A live final word has 1..31 bits when it is partial; never shift by32.
 if(remaining<32)bits&=(1u<<remaining)-1u;
 return bits;
}

// Count all four contiguous components from one uint4 load. The follow-up
// kernel reads this count and only visits an overflowing row's bitmap.
__global__ void count_query_quads(const __grid_constant__ CapArgs a) {
 const int g=blockIdx.x,t=threadIdx.x,nk=__ldg(a.live);
 if(nk<a.seed || nk>a.capacity) {
   if(t<4){const int q=4*g+t; a.attempted[q]=0; atomicOr(a.error+q,1);}
   return;
 }
 const int words=(nk-a.seed+31)/32;
 int count[4]={0,0,0,0};
 for(int i=t;i<words;i+=256) {
   uint4 v=reinterpret_cast<const uint4*>(a.words)[int64_t(g)*a.word_count+i];
   const int n=nk-a.seed-32*i;
   const unsigned live=n>=32?0xffffffffu:((1u<<n)-1);
   count[0]+=__popc(v.x&live); count[1]+=__popc(v.y&live);
   count[2]+=__popc(v.z&live); count[3]+=__popc(v.w&live);
 }
 __shared__ int partial[8][4];
 #pragma unroll
 for(int j=0;j<4;++j) {
   int n=__reduce_add_sync(0xffffffffu,count[j]);
   if((t&31)==0)partial[t/32][j]=n;
 }
 __syncthreads();
 if(t<4) {
   int n=0;
   #pragma unroll
   for(int w=0;w<8;++w)n+=partial[w][t];
   a.attempted[4*g+t]=n;
 }
}

// One CTA owns one query component of the [Q/4,words,4] bitmap.
// Every over-cap row keeps exactly a.query_cap of its ascending eligible ordinals.
// Under-cap rows are untouched. All rows write this call's raw attempted count.
__global__ void cap_query_words_live_nk(const __grid_constant__ CapArgs a) {
 using Reduce=cub::BlockReduce<int,256>;
 using Scan=cub::BlockScan<int,256>;
 __shared__ typename Reduce::TempStorage reduction;
 __shared__ typename Scan::TempStorage scan;
 __shared__ int total,base;
 const int q=blockIdx.x,t=threadIdx.x,nk=__ldg(a.live);
 if(nk<a.seed||nk>a.capacity) {
  if(t==0){a.attempted[q]=0;atomicOr(a.error+q,1);}
  return;
 }
 const int count=(nk-a.seed+31)/32;
 unsigned*row=a.words+int64_t(q/4)*a.word_count*4+(q%4);
 const int attempted=__ldg(a.attempted+q);
 if(attempted<=a.query_cap)return;
 if(t==0){total=attempted;base=0;}
 __syncthreads();
 for(int first=0;first<count;first+=256) {
  const int word=first+t;
  unsigned bits=cap_live_word(a,row,word,count,nk),kept=0u;
  const int n=__popc(bits);
  int offset,tile_count;
  Scan(scan).ExclusiveSum(n,offset,tile_count);
  __syncthreads();
  int ordinal=base+offset;
  if(bits) {
   unsigned remainder=uint64_t(ordinal)*a.query_cap%total;
   while(bits) {
    int bit=__ffs(bits)-1;
    bits&=bits-1;
    remainder+=a.query_cap;
    if(remainder>=unsigned(total)) {kept|=1u<<bit;remainder-=total;}
   }
  }
  if(word<count)row[int64_t(word)*4]=kept;
  __syncthreads();
  if(t==0)base+=tile_count;
  __syncthreads();
 }
}

// Opus R2 3d: 1 CTA per 4-query quad, 8 consecutive uint4 words/thread (100% sector efficiency),
// 1 modulo per component per thread per tile. Bitwise-identical to cap_query_words_live_nk.
__global__ void __launch_bounds__(256) cap_quads_live_nk(const __grid_constant__ CapArgs a) {
  __shared__ int wtot[8][4], run[4];
  const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, nk = __ldg(a.live);
  if (nk < a.seed || nk > a.capacity) {
    if (t < 4) { a.attempted[4 * g + t] = 0; atomicOr(a.error + 4 * g + t, 1); }
    return;
  }
  int total[4];
  unsigned over = 0u;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    total[j] = __ldg(a.attempted + 4 * g + j);
    if (total[j] > a.query_cap) over |= (1u << j);
  }
  if (!over) return;
  const int count = (nk - a.seed + 31) / 32;
  uint4* row = reinterpret_cast<uint4*>(a.words) + int64_t(g) * a.word_count;
  if (t < 4) run[t] = 0;
  __syncthreads();
  for (int first = 0; first < count; first += 2048) {
    uint4 raw[8];
    unsigned live[8];
    int n[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int word = first + 8 * t + i;
      const int rem = nk - a.seed - 32 * word;
      raw[i] = word < count ? row[word] : make_uint4(0u, 0u, 0u, 0u);
      live[i] = rem >= 32 ? 0xffffffffu : (rem <= 0 ? 0u : ((1u << rem) - 1u));
      n[0] += __popc(raw[i].x & live[i]); n[1] += __popc(raw[i].y & live[i]);
      n[2] += __popc(raw[i].z & live[i]); n[3] += __popc(raw[i].w & live[i]);
    }
    int ex[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int v = n[j];
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += y; }
      ex[j] = v - n[j];
      if (lane == 31) wtot[w][j] = v;
    }
    __syncthreads();
    int tile_tot[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int pre = 0, tot = 0;
      #pragma unroll
      for (int k = 0; k < 8; ++k) { pre += (k < w) ? wtot[k][j] : 0; tot += wtot[k][j]; }
      ex[j] += pre + run[j];
      tile_tot[j] = tot;
    }
    uint4 out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = raw[i];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!((over >> j) & 1u)) continue;
      if (!n[j]) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) (&out[i].x)[j] = 0u;
        continue;
      }
      const unsigned T = unsigned(total[j]), C = unsigned(a.query_cap);
      unsigned r = unsigned(uint64_t(ex[j]) * C % T);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        unsigned bits = (&raw[i].x)[j] & live[i], kept = 0u;
        while (bits) {
          const int b = __ffs(bits) - 1;
          bits &= bits - 1;
          r += C;
          if (r >= T) { kept |= (1u << b); r -= T; }
        }
        (&out[i].x)[j] = kept;
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int word = first + 8 * t + i;
      if (word < count) row[word] = out[i];
    }
    __syncthreads();
    if (t < 4) run[t] += tile_tot[t];
    __syncthreads();
  }
}

__device__ __forceinline__ void l2_prefetch_bulk(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

struct PagedArgs {
 int *pool,*table,*head,*status,*error,*solo_counts,*common_counts,*solo_n,*common_n;
 int2 *solo_tasks,*common_tasks;
 unsigned*words;int word_count;
 int nq,nk,max_records,columns,pages,solo_task_cap,common_task_cap;
 int64_t table_stride;
};
__device__ __forceinline__ void page_error(const PagedArgs&a,int row,bool common,int status){
 atomicOr(a.status,status);
 if(common){
  #pragma unroll
  for(int j=0;j<4;++j)atomicOr(a.error+row*4+j,1);
 }else atomicOr(a.error+row,1);
}
// Only live grid(1,Q/4): each page ordinal has one CTA/thread owner.
// Existing CTA barriers order partial-page reuse; H32 starts after this kernel.
__device__ __forceinline__ void publish_owned_page(int*slot,int page){
 asm volatile("st.global.wb.b32 [%0],%1;"::"l"(slot),"r"(page):"memory");
}
__device__ __forceinline__ int ensure_id_page(const PagedArgs&a,int row,int packet,bool common){
 if(packet<0||packet>=a.columns){page_error(a,row,common,2);return -1;}
 int table_row=common?a.nq+row:row;int*slot=a.table+int64_t(table_row)*a.table_stride+packet;
 int old;asm volatile("ld.global.cg.b32 %0,[%1];":"=r"(old):"l"(slot):"memory");
 if(old==-1){
  int page=atomicAdd(a.head,1);
  if(page<0||page>=a.pages){page_error(a,row,common,1);publish_owned_page(slot,-3);return -1;}
  int task=atomicAdd(common?a.common_n:a.solo_n,1);
  int cap=common?a.common_task_cap:a.solo_task_cap;
  if(task<0||task>=cap){page_error(a,row,common,2);publish_owned_page(slot,-3);return -1;}
  (common?a.common_tasks:a.solo_tasks)[task]=make_int2(row,packet*128);
  publish_owned_page(slot,page);return page;
 }
 while(old==-2){__nanosleep(32);old=atomicAdd(slot,0);}
 if(old<0||old>=a.pages){page_error(a,row,common,old==-3?1:2);return -1;}
 return old;
}
}

namespace dosa_next_bounded_common_pages {
// One CTA amortizes each of five stream reservations over 64K raw keys.
// Each thread owns eight coalesced uint4 word reads. Input classification,
// contiguous per-row reservations and shared-page arbitration are unchanged.
// Union only inside the intersection of all four original visible intervals.
__global__ void compact_words_live_nk(const __grid_constant__ PagedArgs capacity,const int*budget,int seed,const int*starts,const int*ends,const int*live_nk){
 using Scan=cub::BlockScan<int,256>;
 __shared__ typename Scan::TempStorage scan;
 __shared__ int aggregate,base,valid,first_page,page_count,pages[513];
 // Each warp may consume a different lane's output work. The second component
 // is the original CUB offset plus the cumulative popcount through this word.
 __shared__ uint2 output_word[8][256];
 __shared__ int thread_end[256];
 __shared__ int epoch_nk;
 int t=threadIdx.x,row=blockIdx.y;
 if(t==0){
  epoch_nk=live_nk[0];
  if(capacity.word_count>0)
   l2_prefetch_bulk(reinterpret_cast<const uint4*>(capacity.words)+int64_t(row)*capacity.word_count,
                    16u*min(2048,capacity.word_count));
 }
 __syncthreads();
 // Validate before subtraction or any word/table access. Caller keeps this
 // scalar immutable through the launch, and resets output counters first.
 if(epoch_nk<seed||epoch_nk>capacity.nk){
  if(t==0)page_error(capacity,row,true,2);
  return;
 }
 PagedArgs a=capacity;
 a.nk=epoch_nk;a.max_records=epoch_nk-seed;
 a.columns=(a.max_records+127)/128;
 int active_words=(a.max_records+31)/32;
 int family=budget[row];bool budget_ok=family==14||family==16||family==20;
 if(!budget_ok){if(t==0)page_error(a,row,true,2);return;}
 int lo=max(max(starts[row*4],starts[row*4+1]),max(starts[row*4+2],starts[row*4+3]));
 int hi=min(min(ends[row*4],ends[row*4+1]),min(ends[row*4+2],ends[row*4+3]));
 // Full live range, always union-any. params are deliberately not consulted:
 // the caller may use them for scan key-health metadata.
 for(int first_tile=0;first_tile<active_words;first_tile+=2048){
 if(t==0){
  const int nx=first_tile+2048;
  if(nx<active_words)
   l2_prefetch_bulk(reinterpret_cast<const uint4*>(a.words)+int64_t(row)*a.word_count+nx,
                    16u*min(2048,active_words-nx));
 }
 int first_word=first_tile+t;
 uint4 packed[8];unsigned common[8];
 #pragma unroll
 for(int j=0;j<8;++j){
  int word=first_word+j*256;
  packed[j]=word<active_words?reinterpret_cast<const uint4*>(a.words)[int64_t(row)*a.word_count+word]:make_uint4(0,0,0,0);
  int key=seed+word*32;
  int remaining=a.nk-key;
  unsigned tail=remaining>=32?0xffffffffu:(remaining<=0?0u:((1u<<remaining)-1u));
  packed[j].x&=tail;packed[j].y&=tail;packed[j].z&=tail;packed[j].w&=tail;
  int left=max(lo-key,0),right=hi-key;
  unsigned lower=left>=32?0u:(0xffffffffu<<min(left,31));
  unsigned upper=right>=32?0xffffffffu:(right<=0?0u:((1u<<min(right,31))-1u));
  unsigned a=packed[j].x,b=packed[j].y,c=packed[j].z,d=packed[j].w;
  common[j]=(a|b|c|d)&lower&upper;
 }
 const int tile_begin=seed+32*first_tile;
 const int tile_end=min(a.nk,tile_begin+32*2048);
 const bool inside_intersection=(lo<=tile_begin && tile_end<=hi);
 #pragma unroll
 for(int stream=0;stream<5;++stream){
  if(stream<4 && inside_intersection)continue;
  bool is_common=stream==4;int output_row=is_common?row:row*4+stream;
  unsigned mask[8];int n=0,offset,total;
  #pragma unroll
  for(int j=0;j<8;++j){
   unsigned value=stream==0?packed[j].x:stream==1?packed[j].y:stream==2?packed[j].z:packed[j].w;
   mask[j]=is_common?common[j]:value&~common[j];n+=__popc(mask[j]);
  }
  Scan(scan).ExclusiveSum(n,offset,total);
  if(t==0)aggregate=total;
  __syncthreads();
  if(!aggregate)continue;
  if(n){
   int word_end=offset;
   #pragma unroll
   for(int j=0;j<8;++j){
    word_end+=__popc(mask[j]);
    output_word[j][t]=make_uint2(mask[j],word_end);
   }
  }
  thread_end[t]=offset+n;
  if(t==0){
   base=atomicAdd((is_common?a.common_counts:a.solo_counts)+output_row,aggregate);valid=0;page_count=0;
   if(base<0||base>=a.max_records)page_error(a,output_row,is_common,2);
   else{
    valid=min(aggregate,a.max_records-base);if(valid<aggregate)page_error(a,output_row,is_common,2);
    first_page=base/128;page_count=(base+valid-1)/128-first_page+1;
    if(page_count>513){page_error(a,output_row,is_common,2);valid=0;page_count=0;}
   }
  }
  __syncthreads();
  for(int page=t;page<page_count;page+=256)pages[page]=ensure_id_page(a,output_row,first_page+page,is_common);
  __syncthreads();
  // Each output rank belongs to exactly one CTA thread, independently of
  // the source owner. Only shared-memory lookups follow; no cross-warp shuffle.
  for(int rank=t;rank<aggregate;rank+=256){
   int search=rank,owner=0;
   #pragma unroll
   for(int step=128;step;step>>=1){
    int boundary=thread_end[owner+step-1];
    if(search>=boundary)owner+=step;
   }
   int source_thread=owner,word=0;
   #pragma unroll
   for(int step=4;step;step>>=1){
    unsigned boundary=output_word[word+step-1][source_thread].y;
    if(search>=int(boundary))word+=step;
   }
   uint2 source=output_word[word][source_thread];
   int bit_rank=search-(int(source.y)-__popc(source.x));
   // PTX fns includes base=0 and numbers set bits from one.
   int bit=__fns(source.x,0,bit_rank+1);
   int64_t position=int64_t(base)+rank;
   if(rank<valid&&position>=0&&position<a.max_records){
    int pg=pages[position/128-first_page];
    if(pg>=0&&pg<a.pages)
     a.pool[int64_t(pg)*128+(position&127)]=seed+(first_tile+source_thread+word*256)*32+bit;
   }
  }
  __syncthreads();
 }
 } // live word tiles
}
}
