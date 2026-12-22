#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_radix_sort.cuh>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace o6_seed5 {

constexpr uint32_t R5_MIN = 0x00800u, R5_MAX = 0xFF7FFu, R5_INV = 0xFFFFFu;
__device__ __forceinline__ uint32_t r5_encode(float s) {
    uint32_t bits = __float_as_uint(s);
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
    uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (~ord) >> 12;
}
__device__ __forceinline__ uint32_t r5_pack(uint32_t cp, uint32_t id) {
    return ((cp >> 8) << 20) | (id & 0xFFFFFu);
}
__device__ __forceinline__ uint32_t f32_ord(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ float ord_f32(uint32_t u) {
    return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}
__device__ __forceinline__ int s_bucket(float s, float inv, float off, bool& bad) {
    float q = fmaf(-s, inv, off);
    bad |= !isfinite(q);
    return q < 0.f ? 0 : (q < 255.f ? int(q) : 255);
}

template <int V>
__global__ __launch_bounds__(256, (V == 0 ? 4 : (V == 1 ? 2 : 3))) void seed5_fused_sm100_kernel(
    const float* __restrict__ scores, int64_t s_stride,
    uint8_t* __restrict__ values, int64_t v_stride,
    int32_t* __restrict__ words, int64_t w_stride,
    int32_t* __restrict__ counts, float* __restrict__ seed_tau, float* __restrict__ safe_tau,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ ends,
    int32_t* __restrict__ fi_lengths, int32_t* __restrict__ err_out,
    const int32_t* __restrict__ live_nk_ptr, int capacity_nk, int seed_n
) {
    using EdgeSort = cub::BlockRadixSort<float, 256, 1, int>;
    __shared__ union {
        uint32_t hist8[8][256];
        struct { EdgeSort::TempStorage sort; float eval[256]; int eid[256]; } tail;
    } smem;
    __shared__ float s_mn[8], s_mx[8], s_tau;
    __shared__ int wsB[8], wsE[8], s_th, s_nb, s_ne, s_off_b, s_off_e, s_bad;

    const int row = gridDim.x - 1 - blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* rptr = scores + int64_t(row) * s_stride;
    const int lnk = live_nk_ptr[0], st = starts[row], en = ends[row];
    const bool meta_ok = (lnk >= seed_n) && (lnk <= capacity_nk) && (st >= 0) && (en >= st) && (en <= lnk);

    float mn = INFINITY, mx = -INFINITY;
    bool nf = false, has_nan = false, unsup = false;
    float4 rv[(V >= 1) ? 12 : 1];
    uint32_t pkb[(V >= 1) ? 12 : 1];
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        float4 v = __ldg(reinterpret_cast<const float4*>(rptr) + i * 256 + t);
        if constexpr (V >= 1) rv[i] = v;
        float xs[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b = __float_as_uint(xs[j]), mag = b & 0x7fffffffu;
            has_nan |= isnan(xs[j]);
            nf |= !isfinite(xs[j]);
            unsup |= (b == 0x80000000u) || (mag != 0u && mag < 0x00800000u);
            if (isfinite(xs[j])) { mn = fminf(mn, xs[j]); mx = fmaxf(mx, xs[j]); }
        }
    }
    bool any_nan = __syncthreads_or(has_nan);
    bool any_nf = __syncthreads_or(nf);
    bool any_unsup = __syncthreads_or(unsup);
    if (t == 0) fi_lengths[row] = 0;
    if (!meta_ok || any_nf) {
        if (t == 0) {
            float bad_t = any_nan ? __uint_as_float(0x7fc00000u) : -INFINITY;
            counts[row] = 0; seed_tau[row] = bad_t; safe_tau[row] = bad_t; err_out[row] = 1;
        }
        return;
    }

    bool use_fallback = any_unsup;
    float inv = 0.f, off = 0.f;
    if (!use_fallback) {
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, d));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        }
        if (lane == 0) { s_mn[warp] = mn; s_mx[warp] = mx; }
        __syncthreads();
        if (t == 0) {
            for (int w = 1; w < 8; ++w) { s_mn[0] = fminf(s_mn[0], s_mn[w]); s_mx[0] = fmaxf(s_mx[0], s_mx[w]); }
        }
        __syncthreads();
        float origin = -s_mx[0], span = fmaxf(-s_mn[0] - origin, 1e-20f);
        inv = 255.f / span; off = __fmul_rn(-origin, inv);
        uint32_t im = __float_as_uint(inv) & 0x7fffffffu;
        if (!(isfinite(origin) && isfinite(off) && inv > 0.f && im >= 0x00800000u && im < 0x7f800000u)) use_fallback = true;
    }

    if (!use_fallback) {
        for (int i = t; i < 8 * 256; i += 256) smem.hist8[0][i] = 0u;
        __syncthreads();
        bool bad_phi = false;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            if constexpr (V >= 1) {
                const float4 v = rv[i];
                const int b0 = s_bucket(v.x, inv, off, bad_phi), b1 = s_bucket(v.y, inv, off, bad_phi);
                const int b2 = s_bucket(v.z, inv, off, bad_phi), b3 = s_bucket(v.w, inv, off, bad_phi);
                pkb[i] = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
                atomicAdd(&smem.hist8[warp][b0], 1u);
                atomicAdd(&smem.hist8[warp][b1], 1u);
                atomicAdd(&smem.hist8[warp][b2], 1u);
                atomicAdd(&smem.hist8[warp][b3], 1u);
            } else {
                float4 v = __ldg(reinterpret_cast<const float4*>(rptr) + i * 256 + t);
                atomicAdd(&smem.hist8[warp][s_bucket(v.x, inv, off, bad_phi)], 1u);
                atomicAdd(&smem.hist8[warp][s_bucket(v.y, inv, off, bad_phi)], 1u);
                atomicAdd(&smem.hist8[warp][s_bucket(v.z, inv, off, bad_phi)], 1u);
                atomicAdd(&smem.hist8[warp][s_bucket(v.w, inv, off, bad_phi)], 1u);
            }
        }
        if (__syncthreads_or(bad_phi)) use_fallback = true;
        else {
            int h = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) h += int(smem.hist8[w][t]);
            int inc = h;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) { int z = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += z; }
            if (lane == 31) wsB[warp] = inc;
            __syncthreads();
            int base = 0;
            #pragma unroll
            for (int w = 0; w < warp; ++w) base += wsB[w];
            int incl = base + inc, excl = incl - h;
            if (excl < 2048 && 2048 <= incl) { s_th = t; s_nb = excl; s_ne = h; }
            if (t == 0) { s_off_b = 0; s_off_e = 0; s_bad = 0; }
            __syncthreads();
            if (s_ne > 256) use_fallback = true;
        }
    }
    if (!use_fallback) {
        const int th = s_th, nb = s_nb;
        bool bad_rec = false, dummy = false;
        unsigned long long bm = 0ull, em = 0ull;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            float4 v = (V >= 1) ? rv[(V >= 1) ? i : 0] : __ldg(reinterpret_cast<const float4*>(rptr) + i * 256 + t);
            float xs[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = (V >= 1) ? int((pkb[(V >= 1) ? i : 0] >> (8 * j)) & 0xffu) : s_bucket(xs[j], inv, off, dummy);
                bm |= (unsigned long long)(b < th) << (4 * i + j);
                em |= (unsigned long long)(b == th) << (4 * i + j);
            }
        }
        int cb = __popcll(bm), ce = __popcll(em), ib = cb, ie = ce;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int zb = __shfl_up_sync(0xffffffffu, ib, d);
            int ze = __shfl_up_sync(0xffffffffu, ie, d);
            if (lane >= d) { ib += zb; ie += ze; }
        }
        if (lane == 31) { wsB[warp] = ib; wsE[warp] = ie; }
        __syncthreads();
        int pre_b = ib - cb, pre_e = ie - ce, tot_b = 0, tot_e = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) { pre_b += wsB[w]; pre_e += wsE[w]; }
            tot_b += wsB[w]; tot_e += wsE[w];
        }
        unsigned long long any_m = bm | em;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            uint32_t nib = uint32_t((any_m >> (4 * i)) & 0xfull);
            if (!nib) continue;
            float4 v = (V >= 1) ? rv[(V >= 1) ? i : 0] : __ldg(reinterpret_cast<const float4*>(rptr) + i * 256 + t);
            float xs[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int id = i * 1024 + t * 4 + j;
                int bit = 4 * i + j;
                if ((bm >> bit) & 1ull) {
                    int at = pre_b++;
                    if (at < 2048) {
                        uint32_t cp = r5_encode(xs[j]);
                        if (cp < R5_MIN || cp > R5_MAX || id < st || id >= en || id >= lnk) { cp = R5_INV; bad_rec = true; }
                        values[int64_t(row) * v_stride + at] = uint8_t(cp);
                        words[int64_t(row) * w_stride + at] = int32_t(r5_pack(cp, uint32_t(id)));
                    } else bad_rec = true;
                } else if ((em >> bit) & 1ull) {
                    int at = pre_e++;
                    if (at < 256) { smem.tail.eval[at] = xs[j]; smem.tail.eid[at] = id; }
                    else bad_rec = true;
                }
            }
        }
        if (bad_rec || dummy) atomicOr(&s_bad, 1);
        __syncthreads();
        if (tot_b != nb || tot_e != s_ne || s_bad != 0) use_fallback = true;
        else {
            float key[1] = { t < s_ne ? smem.tail.eval[t] : -INFINITY };
            int id[1] = { t < s_ne ? smem.tail.eid[t] : -1 };
            __syncthreads();
            EdgeSort(smem.tail.sort).SortDescending(key, id);
            int needed = 2048 - nb;
            bool e_bad = false;
            if (t < needed) {
                uint32_t cp = r5_encode(key[0]);
                if (id[0] < st || id[0] >= en || id[0] >= seed_n || id[0] >= lnk || !isfinite(key[0]) || cp < R5_MIN || cp > R5_MAX) e_bad = true;
                else {
                    values[int64_t(row) * v_stride + nb + t] = uint8_t(cp);
                    words[int64_t(row) * w_stride + nb + t] = int32_t(r5_pack(cp, uint32_t(id[0])));
                }
                if (t == needed - 1) s_tau = key[0];
            }
            if (__syncthreads_or(e_bad)) {
                if (t == 0) { counts[row] = 0; seed_tau[row] = s_tau; safe_tau[row] = s_tau; err_out[row] = 1; }
                return;
            }
            if (t == 0) {
                uint32_t tcp = r5_encode(s_tau);
                bool tau_ok = isfinite(s_tau) && tcp >= R5_MIN && tcp <= R5_MAX;
                counts[row] = tau_ok ? 2048 : 0; seed_tau[row] = s_tau;
                safe_tau[row] = s_tau; err_out[row] = tau_ok ? 0 : 1;
            }
            return;
        }
    }

    // Exact 4-pass IEEE-ordered radix Top-2048 fallback (handles >256 ties, -0.0f, subnormals)
    uint32_t prefix = 0u, mask = 0u;
    int rem = 2048;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        for (int i = t; i < 8 * 256; i += 256) smem.hist8[0][i] = 0u;
        __syncthreads();
        for (int idx = t; idx < seed_n; idx += 256) {
            uint32_t u = f32_ord(rptr[idx]);
            if ((u & mask) == prefix) atomicAdd(&smem.hist8[warp][(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int acc = 0, chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int cnt = 0;
                for (int w = 0; w < 8; ++w) cnt += int(smem.hist8[w][b]);
                if (acc + cnt >= rem) { chosen = b; s_nb = acc; break; }
                acc += cnt;
            }
            s_th = chosen;
        }
        __syncthreads();
        rem -= s_nb; prefix |= (uint32_t(s_th) << shift); mask |= (0xffu << shift);
    }
    if (t == 0) { s_off_b = 0; s_off_e = 0; s_bad = 0; }
    __syncthreads();
    for (int base = 0; base < seed_n; base += 256) {
        int idx = base + t;
        float sv = (idx < seed_n) ? rptr[idx] : -INFINITY;
        uint32_t u = (idx < seed_n) ? f32_ord(sv) : 0u;
        bool is_gt = (idx < seed_n) && (u > prefix);
        bool is_eq = (idx < seed_n) && (u == prefix);
        int slot = -1;
        if (is_gt) slot = atomicAdd(&s_off_b, 1);
        uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) wsE[warp] = __popc(eq_m);
        __syncthreads();
        if (is_eq) {
            int bef = s_off_e;
            #pragma unroll
            for (int w = 0; w < warp; ++w) bef += wsE[w];
            bef += __popc(eq_m & ((1u << lane) - 1u));
            if (bef < rem) slot = (2048 - rem) + bef;
        }
        __syncthreads();
        if (t == 0) {
            int step_e = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) step_e += wsE[w];
            s_off_e += step_e;
        }
        __syncthreads();
        if (slot >= 0 && slot < 2048) {
            uint32_t cp = r5_encode(sv);
            bool ok = isfinite(sv) && __float_as_uint(sv) != 0x80000000u && cp >= R5_MIN && cp <= R5_MAX && idx >= st && idx < en && idx < lnk;
            if (!ok) { cp = R5_INV; atomicOr(&s_bad, 1); }
            values[int64_t(row) * v_stride + slot] = uint8_t(cp);
            words[int64_t(row) * w_stride + slot] = int32_t(r5_pack(cp, uint32_t(idx)));
        }
    }
    __syncthreads();
    if (t == 0) {
        float tv = ord_f32(prefix); uint32_t tcp = r5_encode(tv);
        bool ok = (s_bad == 0) && isfinite(tv) && __float_as_uint(tv) != 0x80000000u && tcp >= R5_MIN && tcp <= R5_MAX;
        counts[row] = ok ? 2048 : 0; seed_tau[row] = tv;
        safe_tau[row] = tv;
        err_out[row] = ok ? 0 : 1;
    }
}

// ---------------------------------------------------------------------------------------------
// Seed selection V2 has the same outputs (values/words slot layout, counts, taus, errors) as
// seed5_fused_sm100_kernel<0>, fewer instructions:
//  * pass 1: rot1(bits) max/min tracks NaN/Inf/-0/subnormal; unconditional fminf/fmaxf (any nonfinite
//    element returns before mn/mx are used); REDUX block reduction in one barrier.
//  * pass 2: the per-element !isfinite(q) test is replaced by the row endpoints: q(s)=fmaf(-s,inv,off)
//    is monotone non-increasing in s (inv>0, RN rounding monotone), so all q are finite iff
//    q(max) and q(min) are; bucket via clamp + round-down magic add (exact floor on [0,255]).
//  * pass 3: b<th <=> q<th (th>0), b<=th <=> q<th+1 (th<255): no bucket recomputation.
//  * pass 4: iterate only set bits (ascending bit = 4i+j == original (i,j) order), scalar reload.
// STAGE: below-threshold records are staged in smem and flushed coalesced (exact bytes [0,nb)).
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t v2_bucket(float s, float inv, float off) {
    const float q = fmaf(-s, inv, off);
    const float qc = fminf(fmaxf(q, 0.f), 255.f);
    return __float_as_uint(__fadd_rd(qc, 8388608.f)) & 0xffu;
}

template <bool STAGE>
__global__ __launch_bounds__(256, 4) void seed5_v2r_kernel(
    const float* __restrict__ scores, int64_t s_stride,
    uint8_t* __restrict__ values, int64_t v_stride,
    int32_t* __restrict__ words, int64_t w_stride,
    int32_t* __restrict__ counts, float* __restrict__ seed_tau, float* __restrict__ safe_tau,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ ends,
    int32_t* __restrict__ fi_lengths, int32_t* __restrict__ err_out,
    const int32_t* __restrict__ live_nk_ptr, int capacity_nk, int seed_n
) {
    __shared__ union {
        uint32_t hist8[8][256];
        struct { float eval[256]; int eid[256]; } tail;
    } smem;
    __shared__ __align__(16) uint32_t s_stw[STAGE ? 2048 : 1];
    __shared__ __align__(16) uint8_t s_stv[STAGE ? 2048 : 4];
    __shared__ uint32_t s_red[4][8];
    __shared__ float s_tau;
    __shared__ int wsB[8], wsE[8], s_th, s_nb, s_ne, s_off_b, s_off_e, s_bad;
    constexpr uint32_t FULL = 0xffffffffu;

    const int row = gridDim.x - 1 - blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* rptr = scores + int64_t(row) * s_stride;
    const int lnk = live_nk_ptr[0], st = starts[row], en = ends[row];
    const bool meta_ok = (lnk >= seed_n) && (lnk <= capacity_nk) && (st >= 0) && (en >= st) && (en <= lnk);

    float mn = INFINITY, mx = -INFINITY;
    uint32_t rmax = 0u, rm1 = 0xffffffffu;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        float4 v = __ldg(reinterpret_cast<const float4*>(rptr) + i * 256 + t);
        float xs[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = __float_as_uint(xs[j]);
            const uint32_t r = __funnelshift_l(u, u, 1);   // (mag << 1) | sign
            rmax = max(rmax, r);
            rm1 = min(rm1, r - 1u);
            mn = fminf(mn, xs[j]); mx = fmaxf(mx, xs[j]);
        }
    }
    rmax = __reduce_max_sync(FULL, rmax);
    rm1 = __reduce_min_sync(FULL, rm1);
    const uint32_t omn = __reduce_min_sync(FULL, f32_ord(mn));
    const uint32_t omx = __reduce_max_sync(FULL, f32_ord(mx));
    if (lane == 0) { s_red[0][warp] = rmax; s_red[1][warp] = rm1; s_red[2][warp] = omn; s_red[3][warp] = omx; }
    for (int i = t; i < 8 * 256; i += 256) smem.hist8[0][i] = 0u;
    __syncthreads();
    uint32_t R = s_red[0][0], M1 = s_red[1][0], OMN = s_red[2][0], OMX = s_red[3][0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        R = max(R, s_red[0][w]); M1 = min(M1, s_red[1][w]);
        OMN = min(OMN, s_red[2][w]); OMX = max(OMX, s_red[3][w]);
    }
    const bool any_nan = R >= 0xff000002u;      // some |x| > inf bits
    const bool any_nf = R >= 0xff000000u;       // some |x| >= inf bits
    const bool any_unsup = M1 < 0x00ffffffu;    // some -0.0f or subnormal
    if (t == 0) fi_lengths[row] = 0;
    if (!meta_ok || any_nf) {
        if (t == 0) {
            float bad_t = any_nan ? __uint_as_float(0x7fc00000u) : -INFINITY;
            counts[row] = 0; seed_tau[row] = bad_t; safe_tau[row] = bad_t; err_out[row] = 1;
        }
        return;
    }

    bool use_fallback = any_unsup;
    float inv = 0.f, off = 0.f;
    if (!use_fallback) {
        const float bmn = ord_f32(OMN), bmx = ord_f32(OMX);
        float origin = -bmx, span = fmaxf(-bmn - origin, 1e-20f);
        inv = 255.f / span; off = __fmul_rn(-origin, inv);
        uint32_t im = __float_as_uint(inv) & 0x7fffffffu;
        if (!(isfinite(origin) && isfinite(off) && inv > 0.f && im >= 0x00800000u && im < 0x7f800000u)) use_fallback = true;
        else if (!(isfinite(fmaf(-bmx, inv, off)) && isfinite(fmaf(-bmn, inv, off)))) use_fallback = true;
    }

    if (!use_fallback) {
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            float4 v = __ldg(reinterpret_cast<const float4*>(rptr) + i * 256 + t);
            atomicAdd(&smem.hist8[warp][v2_bucket(v.x, inv, off)], 1u);
            atomicAdd(&smem.hist8[warp][v2_bucket(v.y, inv, off)], 1u);
            atomicAdd(&smem.hist8[warp][v2_bucket(v.z, inv, off)], 1u);
            atomicAdd(&smem.hist8[warp][v2_bucket(v.w, inv, off)], 1u);
        }
        __syncthreads();
        int h = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) h += int(smem.hist8[w][t]);
        int inc = h;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int z = __shfl_up_sync(FULL, inc, d); if (lane >= d) inc += z; }
        if (lane == 31) wsB[warp] = inc;
        __syncthreads();
        int base = 0;
        #pragma unroll
        for (int w = 0; w < warp; ++w) base += wsB[w];
        int incl = base + inc, excl = incl - h;
        if (excl < 2048 && 2048 <= incl) { s_th = t; s_nb = excl; s_ne = h; }
        if (t == 0) { s_off_b = 0; s_off_e = 0; s_bad = 0; }
        __syncthreads();
        if (s_ne > 256) use_fallback = true;
    }
    if (!use_fallback) {
        const int th = s_th, nb = s_nb;
        const float lo = th == 0 ? -INFINITY : float(th);
        const float hi = th == 255 ? INFINITY : float(th + 1);
        uint32_t bl = 0u, bh = 0u, ll = 0u, lh = 0u;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            float4 v = __ldg(reinterpret_cast<const float4*>(rptr) + i * 256 + t);
            float xs[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q = fmaf(-xs[j], inv, off);
                const int bit = 4 * i + j;
                if (bit < 32) {
                    if (q < lo) bl |= 1u << bit;
                    if (q < hi) ll |= 1u << bit;
                } else {
                    if (q < lo) bh |= 1u << (bit - 32);
                    if (q < hi) lh |= 1u << (bit - 32);
                }
            }
        }
        const int cb = __popc(bl) + __popc(bh);
        const int ce = __popc(ll & ~bl) + __popc(lh & ~bh);
        int ib = cb, ie = ce;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int zb = __shfl_up_sync(FULL, ib, d);
            int ze = __shfl_up_sync(FULL, ie, d);
            if (lane >= d) { ib += zb; ie += ze; }
        }
        if (lane == 31) { wsB[warp] = ib; wsE[warp] = ie; }
        __syncthreads();
        int pre_b = ib - cb, pre_e = ie - ce, tot_b = 0, tot_e = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) { pre_b += wsB[w]; pre_e += wsE[w]; }
            tot_b += wsB[w]; tot_e += wsE[w];
        }
        bool bad_rec = false;
        uint8_t* vrow = values + int64_t(row) * v_stride;
        int32_t* wrow = words + int64_t(row) * w_stride;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t m_all = half ? lh : ll;
            const uint32_t m_below = half ? bh : bl;
            while (m_all) {
                const int b = __ffs(m_all) - 1;
                m_all &= m_all - 1u;
                const int bit = half * 32 + b;
                const int id = (bit >> 2) * 1024 + t * 4 + (bit & 3);
                const float x = __ldg(rptr + id);
                if ((m_below >> b) & 1u) {
                    const int at = pre_b++;
                    if (at < 2048) {
                        uint32_t cp = r5_encode(x);
                        if (cp < R5_MIN || cp > R5_MAX || id < st || id >= en || id >= lnk) { cp = R5_INV; bad_rec = true; }
                        if constexpr (STAGE) {
                            s_stv[at] = uint8_t(cp);
                            s_stw[at] = r5_pack(cp, uint32_t(id));
                        } else {
                            vrow[at] = uint8_t(cp);
                            wrow[at] = int32_t(r5_pack(cp, uint32_t(id)));
                        }
                    } else bad_rec = true;
                } else {
                    const int at = pre_e++;
                    if (at < 256) { smem.tail.eval[at] = x; smem.tail.eid[at] = id; }
                    else bad_rec = true;
                }
            }
        }
        if (bad_rec) atomicOr(&s_bad, 1);
        __syncthreads();
        if (tot_b != nb || tot_e != s_ne || s_bad != 0) use_fallback = true;
        else {
            if constexpr (STAGE) {
                for (int k = t; k < nb; k += 256) wrow[k] = int32_t(s_stw[k]);
                const int nb4 = nb & ~3;
                for (int k = t * 4; k < nb4; k += 1024)
                    *reinterpret_cast<uint32_t*>(vrow + k) = *reinterpret_cast<const uint32_t*>(s_stv + k);
                if (t < nb - nb4) vrow[nb4 + t] = s_stv[nb4 + t];
            }
            const int ne = s_ne, needed = 2048 - nb;
            bool e_bad = false;
            if (t < ne) {
                const float kt = smem.tail.eval[t];
                int rank = 0;
                #pragma unroll 4
                for (int j = 0; j < ne; ++j) {
                    const float kj = smem.tail.eval[j];
                    rank += int(kj > kt) + int((kj == kt) & (j < t));
                }
                if (rank < needed) {
                    const int id = smem.tail.eid[t];
                    const uint32_t cp = r5_encode(kt);
                    if (id < st || id >= en || id >= seed_n || id >= lnk || !isfinite(kt) || cp < R5_MIN || cp > R5_MAX) e_bad = true;
                    else {
                        vrow[nb + rank] = uint8_t(cp);
                        wrow[nb + rank] = int32_t(r5_pack(cp, uint32_t(id)));
                    }
                    if (rank == needed - 1) s_tau = kt;
                }
            }
            if (__syncthreads_or(e_bad)) {
                if (t == 0) { counts[row] = 0; seed_tau[row] = s_tau; safe_tau[row] = s_tau; err_out[row] = 1; }
                return;
            }
            if (t == 0) {
                const uint32_t tcp = r5_encode(s_tau);
                const bool tau_ok = isfinite(s_tau) && tcp >= R5_MIN && tcp <= R5_MAX;
                counts[row] = tau_ok ? 2048 : 0; seed_tau[row] = s_tau;
                safe_tau[row] = s_tau; err_out[row] = tau_ok ? 0 : 1;
            }
            return;
        }
    }

    // Exact 4-pass IEEE-ordered radix Top-2048 fallback (verbatim from seed5_fused_sm100_kernel)
    uint32_t prefix = 0u, mask = 0u;
    int rem = 2048;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        for (int i = t; i < 8 * 256; i += 256) smem.hist8[0][i] = 0u;
        __syncthreads();
        for (int idx = t; idx < seed_n; idx += 256) {
            uint32_t u = f32_ord(rptr[idx]);
            if ((u & mask) == prefix) atomicAdd(&smem.hist8[warp][(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int acc = 0, chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int cnt = 0;
                for (int w = 0; w < 8; ++w) cnt += int(smem.hist8[w][b]);
                if (acc + cnt >= rem) { chosen = b; s_nb = acc; break; }
                acc += cnt;
            }
            s_th = chosen;
        }
        __syncthreads();
        rem -= s_nb; prefix |= (uint32_t(s_th) << shift); mask |= (0xffu << shift);
    }
    if (t == 0) { s_off_b = 0; s_off_e = 0; s_bad = 0; }
    __syncthreads();
    for (int base = 0; base < seed_n; base += 256) {
        int idx = base + t;
        float sv = (idx < seed_n) ? rptr[idx] : -INFINITY;
        uint32_t u = (idx < seed_n) ? f32_ord(sv) : 0u;
        bool is_gt = (idx < seed_n) && (u > prefix);
        bool is_eq = (idx < seed_n) && (u == prefix);
        int slot = -1;
        if (is_gt) slot = atomicAdd(&s_off_b, 1);
        uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) wsE[warp] = __popc(eq_m);
        __syncthreads();
        if (is_eq) {
            int bef = s_off_e;
            #pragma unroll
            for (int w = 0; w < warp; ++w) bef += wsE[w];
            bef += __popc(eq_m & ((1u << lane) - 1u));
            if (bef < rem) slot = (2048 - rem) + bef;
        }
        __syncthreads();
        if (t == 0) {
            int step_e = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) step_e += wsE[w];
            s_off_e += step_e;
        }
        __syncthreads();
        if (slot >= 0 && slot < 2048) {
            uint32_t cp = r5_encode(sv);
            bool ok = isfinite(sv) && __float_as_uint(sv) != 0x80000000u && cp >= R5_MIN && cp <= R5_MAX && idx >= st && idx < en && idx < lnk;
            if (!ok) { cp = R5_INV; atomicOr(&s_bad, 1); }
            values[int64_t(row) * v_stride + slot] = uint8_t(cp);
            words[int64_t(row) * w_stride + slot] = int32_t(r5_pack(cp, uint32_t(idx)));
        }
    }
    __syncthreads();
    if (t == 0) {
        float tv = ord_f32(prefix); uint32_t tcp = r5_encode(tv);
        bool ok = (s_bad == 0) && isfinite(tv) && __float_as_uint(tv) != 0x80000000u && tcp >= R5_MIN && tcp <= R5_MAX;
        counts[row] = ok ? 2048 : 0; seed_tau[row] = tv;
        safe_tau[row] = tv;
        err_out[row] = ok ? 0 : 1;
    }
}

inline void launch_seed5_v2r(
    torch::Tensor scores, torch::Tensor values, torch::Tensor words,
    torch::Tensor counts, torch::Tensor seed_tau, torch::Tensor safe_tau,
    torch::Tensor starts, torch::Tensor ends, torch::Tensor fi_lengths,
    torch::Tensor err_out, torch::Tensor live_nk, int64_t capacity_nk, int64_t seed_n
) {
    c10::cuda::CUDAGuard guard(scores.device());
    int rows = int(scores.size(0));
    TORCH_CHECK(scores.stride(1) == 1 && scores.size(1) >= 12288 && (scores.stride(0) % 4) == 0 &&
                (reinterpret_cast<uintptr_t>(scores.data_ptr()) % 16) == 0, "seed5_v2r: float4-aligned [rows, >=12288] logits");
    seed5_v2r_kernel<false><<<rows, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        scores.data_ptr<float>(), scores.stride(0),
        values.data_ptr<uint8_t>(), values.stride(0),
        words.data_ptr<int32_t>(), words.stride(0),
        counts.data_ptr<int32_t>(), seed_tau.data_ptr<float>(), safe_tau.data_ptr<float>(),
        starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
        fi_lengths.data_ptr<int32_t>(), err_out.data_ptr<int32_t>(),
        live_nk.data_ptr<int32_t>(), int(capacity_nk), int(seed_n)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace o6_seed5
