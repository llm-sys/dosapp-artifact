#pragma once
#include <limits>
#include "bounded_common_pages_v5.cuh"

// Caller contract for EVERY replay:
// - Fresh full-live bitmap in original [Q/4,words,4] layout, prepared-K IDs,
//   already masked to each query's visibility (the native scan does this).
// - The live NK scalar and inputs remain immutable through both launches.
// - Clear current live page-table columns to -1; zero head/status, both row
//   count arrays and both task counters. Preserve any existing query errors.
//   This allocator must not reuse fixed-solo page-table entries.
// - Retain the original exact H32 seed/completion/Record5 selector/recovery,
//   with completed-record row capacity >=2048+5*query_cap.
// Stage1 changes the bitmap in place. Reusing it for another policy requires
// a fresh scan or a saved copy of the pre-cap bitmap.
// params is accepted for ABI compatibility but never controls a window or
// sharing threshold. Sharing is always union-any over the full live suffix.
//
// Let C=query_cap (12288 or 16384). Each capped query has <=C bits. In each q4 group common IDs
// are a union of at most4C IDs, and each solo stream is a subset of <=C IDs.
// Hence one query receives <=2048+5C completed records. Stored common
// IDs occur once, replacing their input memberships; solo/common are disjoint.
// Total stored IDs <=Q*C. Across Q+Q/4 streams, partial pages add at most
// 127*(Q+Q/4) slots. The original Q*32768-ID pool exceeds this bound.
namespace dosa_next_bounded_common {

 void compact(
    std::vector<torch::Tensor> streams,torch::Tensor pool,torch::Tensor table,
    torch::Tensor head,torch::Tensor status,torch::Tensor error,
    torch::Tensor words,torch::Tensor budget,int64_t seed,int64_t nk,
    torch::Tensor starts,torch::Tensor ends,torch::Tensor live,
    torch::Tensor params,torch::Tensor attempted,int64_t query_cap=12288,
    bool count_attempted=true,bool quad_cap=true) {
 using namespace dosa_next_bounded_common_pages;
 TORCH_CHECK(streams.size()==6&&words.dim()==3&&words.size(2)==4&&
             pool.dim()==2&&table.dim()==2,"bounded common word/page shapes");
 const int64_t nq64=words.size(0)*4,nw64=words.size(1);
 TORCH_CHECK(nq64>0&&nq64%4==0&&nq64+nq64/4<=std::numeric_limits<int>::max(),
             "bounded common Q4 extent");
 TORCH_CHECK((seed==12288||seed==0)&&nk>=seed&&nk<=(1<<20),
             "original12K seed or explicit HOT-off0; fixed Record5 K capacity");
 TORCH_CHECK(nw64==(nk-seed+31)/32,"physical bitmap pitch covers K capacity");
 TORCH_CHECK(query_cap==12288||query_cap==16384,"explicit supported query cap");
 const int QueryCap=int(query_cap);
 const int nq=int(nq64),nw=int(nw64);
 for(const auto&t:{pool,head,status,error,words,budget,starts,ends,live,attempted})
  TORCH_CHECK(t.is_cuda()&&t.device()==words.device()&&t.is_contiguous()&&
              t.scalar_type()==torch::kInt32,"owned contiguous int32 buffers");
 for(const auto&t:streams)
  TORCH_CHECK(t.is_cuda()&&t.device()==words.device()&&t.is_contiguous()&&
              t.scalar_type()==torch::kInt32,"owned contiguous int32 streams");
 TORCH_CHECK(params.is_cuda()&&params.device()==words.device()&&params.is_contiguous()&&
             params.scalar_type()==torch::kFloat32&&params.numel()>=3,
             "F32 params retained for emit ABI compatibility");
 TORCH_CHECK(table.is_cuda()&&table.device()==words.device()&&table.scalar_type()==torch::kInt32&&
             table.stride(1)==1&&table.stride(0)>=table.size(1),"physical page-table row stride");
 TORCH_CHECK(live.dim()==1&&live.numel()==1&&starts.numel()==nq&&ends.numel()==nq&&
             attempted.numel()==nq,"live NK and query metadata capacity");
 TORCH_CHECK(pool.size(1)==128&&pool.size(0)>0&&pool.size(0)<=std::numeric_limits<int>::max(),
             "128-ID physical pool pages");
 TORCH_CHECK(table.size(0)==nq+nq/4&&table.size(1)>=(nk-seed+127)/128&&
             table.size(1)<=std::numeric_limits<int>::max(),"original full-width solo/common table");
 TORCH_CHECK(error.numel()==nq&&budget.numel()==nq/4&&head.numel()==1&&status.numel()==1,
             "query/status capacities");
 TORCH_CHECK(streams[0].numel()==nq&&streams[3].numel()==nq/4&&
             streams[2].numel()==1&&streams[5].numel()==1,"solo/common count capacities");
 const int64_t maximum_pages=(nq64*QueryCap+127*(nq64+nq64/4))/128;
 TORCH_CHECK(pool.size(0)>=maximum_pages,"pool covers all capped IDs plus partial-page slack");
 // Solo: Q streams of at most C IDs. Common: Q/4 streams of at most4C IDs.
 // Each task array therefore needs at most Q*C/128 entries.
 const int64_t maximum_tasks=nq64*(QueryCap/128);
 for(int i:{1,4})
  TORCH_CHECK(streams[i].dim()==2&&streams[i].size(1)==2&&
              streams[i].size(0)>=maximum_tasks&&streams[i].size(0)<=std::numeric_limits<int>::max(),
              "task arrays cover every bounded128-ID page");
 TORCH_CHECK(nw==0||reinterpret_cast<uintptr_t>(words.data_ptr<int>())%alignof(uint4)==0,
             "uint4 bitmap alignment");

 PagedArgs pg{};
 pg.pool=pool.data_ptr<int>();pg.table=table.data_ptr<int>();pg.head=head.data_ptr<int>();
 pg.status=status.data_ptr<int>();pg.error=error.data_ptr<int>();
 pg.solo_counts=streams[0].data_ptr<int>();pg.solo_tasks=reinterpret_cast<int2*>(streams[1].data_ptr<int>());
 pg.solo_n=streams[2].data_ptr<int>();pg.common_counts=streams[3].data_ptr<int>();
 pg.common_tasks=reinterpret_cast<int2*>(streams[4].data_ptr<int>());pg.common_n=streams[5].data_ptr<int>();
 pg.words=reinterpret_cast<unsigned*>(words.data_ptr<int>());pg.word_count=nw;
 pg.nq=nq;pg.nk=int(nk);pg.max_records=int(nk-seed);pg.columns=int(table.size(1));
 pg.table_stride=table.stride(0);pg.pages=int(pool.size(0));
 pg.solo_task_cap=int(streams[1].size(0));pg.common_task_cap=int(streams[4].size(0));
 CapArgs cap{pg.words,live.data_ptr<int>(),attempted.data_ptr<int>(),error.data_ptr<int>(),
             nq,nw,int(nk),int(seed),QueryCap};
 c10::cuda::CUDAGuard guard(words.device());
 auto stream=at::cuda::getCurrentCUDAStream();
 // Same-stream kernel ordering makes every capped component visible to q4.
 // With count_attempted=false the caller guarantees attempted[q] already equals the
 // popcount of row q of the fresh bitmap over [seed, live) (the counted relaxed scan accumulates it while
 // writing the bitmap). count_query_quads' invalid-live branch (attempted=0, error|=1) is repeated verbatim
 // by cap_query_words_live_nk for every row, so skipping it changes nothing on that path either.
 if(count_attempted){
  count_query_quads<<<nq/4,256,0,stream>>>(cap);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
 }
 if(quad_cap){
  cap_quads_live_nk<<<nq/4,256,0,stream>>>(cap);
 }else{
  cap_query_words_live_nk<<<nq,256,0,stream>>>(cap);
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
  compact_words_live_nk<<<dim3(1,nq/4),256,0,stream>>>(
      pg,budget.data_ptr<int>(),int(seed),starts.data_ptr<int>(),ends.data_ptr<int>(),live.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool SelfZero = false, bool Merged = false>
void compact_v5(std::vector<torch::Tensor> streams,torch::Tensor pool,torch::Tensor table,
    torch::Tensor head,torch::Tensor status,torch::Tensor error,torch::Tensor words,torch::Tensor budget,
    int64_t seed,int64_t nk,torch::Tensor starts,torch::Tensor ends,torch::Tensor live,
    torch::Tensor params,torch::Tensor attempted,int64_t query_cap,
    dosa_next_bounded_common_pages_v5::ScanGuard guard) {
 using namespace dosa_next_bounded_common_pages;
 TORCH_CHECK(streams.size()==6,"solo/common count, task and counter streams");
 for(const auto& x:streams)TORCH_CHECK(x.is_cuda()&&x.device()==words.device()&&x.is_contiguous()&&x.scalar_type()==torch::kInt,"contiguous int32 stream");
 for(const auto& x:{pool,table,head,status,error,words,budget,starts,ends,live,attempted})
  TORCH_CHECK(x.is_cuda()&&x.device()==words.device()&&x.is_contiguous()&&x.scalar_type()==torch::kInt,"contiguous int32 compact state");
 const int nq=starts.numel(),nw=words.size(1),QueryCap=int(query_cap);
 const int max_records=int(nk-seed),columns=(max_records+127)/128;
 PagedArgs pg{pool.data_ptr<int>(),table.data_ptr<int>(),head.data_ptr<int>(),status.data_ptr<int>(),
              error.data_ptr<int>(),streams[0].data_ptr<int>(),streams[3].data_ptr<int>(),
              streams[2].data_ptr<int>(),streams[5].data_ptr<int>(),
              reinterpret_cast<int2*>(streams[1].data_ptr<int>()),
              reinterpret_cast<int2*>(streams[4].data_ptr<int>()),
              reinterpret_cast<unsigned*>(words.data_ptr<int>()),nw,
              nq,int(nk),max_records,columns,int(pool.size(0)),
              int(streams[1].size(0)),int(streams[4].size(0)),table.stride(0)};
 CapArgs cap{reinterpret_cast<unsigned*>(words.data_ptr<int>()),live.data_ptr<int>(),
             attempted.data_ptr<int>(),error.data_ptr<int>(),
             nq,nw,int(nk),int(seed),QueryCap};
 c10::cuda::CUDAGuard cguard(words.device());
 auto stream=at::cuda::getCurrentCUDAStream();
 cap_quads_live_nk<<<nq/4,256,0,stream>>>(cap);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 if constexpr (Merged) {
   // The unused solo task array holds Q/4 union lengths and the three
   // scheduler words. No live table or seed storage is aliased.
   TORCH_CHECK(nq % 4 == 0 && seed == 12288 && nk > seed && nk <= 65536 &&
               pool.size(1) == 128 && pool.size(0) >= int64_t(nq/4)*columns &&
               streams[1].numel() >= nq/4+3 && streams[4].size(1) == 2 &&
               streams[4].size(0) >= int64_t(nq/4)*((max_records+4095)/4096),
               "merged Q4 fixed rows and job capacity");
   int* counts = streams[1].data_ptr<int>();
   int* state = counts + nq/4;
   C10_CUDA_CHECK(cudaMemsetAsync(state, 0, 3*sizeof(int), stream));
   if (nk <= 32768)
     dosa_next_bounded_common_pages_v5::compact_merged_q4<3><<<nq/4,256,0,stream>>>(
       pg,budget.data_ptr<int>(),int(seed),starts.data_ptr<int>(),ends.data_ptr<int>(),
       live.data_ptr<int>(),counts,state);
   else
     dosa_next_bounded_common_pages_v5::compact_merged_q4<7><<<nq/4,256,0,stream>>>(
       pg,budget.data_ptr<int>(),int(seed),starts.data_ptr<int>(),ends.data_ptr<int>(),
       live.data_ptr<int>(),counts,state);
 } else {
   dosa_next_bounded_common_pages_v5::compact_words_live_nk_v5<SelfZero><<<dim3(1,nq/4),256,0,stream>>>(
       pg,budget.data_ptr<int>(),int(seed),starts.data_ptr<int>(),ends.data_ptr<int>(),live.data_ptr<int>(),guard);
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace dosa_next_bounded_common
