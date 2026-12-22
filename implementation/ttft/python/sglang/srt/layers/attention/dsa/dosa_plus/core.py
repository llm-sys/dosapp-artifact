"""Unified DoSA++ Q4 2:2 prefill core for H=32 and H=64 (one class, direct methods).

``DoSAPlusCore`` replaces the historical ``CommonCore`` + ``NativeCore`` +
``RetainedHybridFilter`` + ``ArenaCore32/64`` stack and the runtime installers
``install_v2_kernels`` / ``install_concurrent_core``. Stage order, kernel
arguments and tensor geometry are taken from:

* ``refs/v8_fair/agy_short_core.py``      ``_agy_run_eager`` / ``_filter_scan_compact``
* ``refs/v8_fair/unified_kernels.py``     ``_CountedScanV7``, ``ensure_v7_meta_bufs``, arena views
* ``refs/v8_fair/unified_{glm,h64}_selector.py``  ``_attach_arena_views``
* the historical ``CommonCore.bind`` / ``NativeCore.__init__`` allocations
* ``refs/q4_active/routed_filter32.py``   ``RetainedHybridFilter.allocate`` (``ext.*`` buffers)

There is no source rewriting, no attribute proxy and no per-instance method
patching; head-count differences are plain branches on ``self.heads``.

Pipeline of :meth:`DoSAPlusCore.run` (``v8_fair`` order)::

    refresh_ordered (before replay) -> clear_live_table_v2
    deep_gemm seed12K logits -> seed5_v4 (H32 or merged) | seed5_v2r (other H64)      [seed half]
    inv_and_key_health -> global/local sample+focus -> coarse 8-bin grouping
      -> grouped_segment_sm100 -> rank_pack_v2b -> v7_tile_meta
      -> emit_relaxed_count_v7 -> compact_v5                            [filter half]
    merge_seed_error -> exact_merged -> short_topk                     [short]
                     or exact_solo -> exact_common -> select_dense5 -> complete_fused
    conditional recovery -> dual_publish (outside replay for variable output addresses)

The seed and filter halves are independent and may overlap on two streams.
"""

from __future__ import annotations

from types import SimpleNamespace

import deep_gemm
import numpy as np
import torch

from .arena import get_dev_sync
from .config import INDEX_SEED, optimal_scan_parts, pool_bounds, sample_ids
from .recovery import REPLAY_BATCH, Recovery, build_leaf_selectors
from .triton_ops import (
    cache_grouped_samples,
    dual_publish,
    global_sample_sm100_v3,
    local_sample_sm100_v3,
    prefix_sample_bins,
    tag_sample_columns,
)

__all__ = ["DoSAPlusCore"]

TOPK = 2048
CALIBRATION_SAMPLES = 512
THRESHOLD_SAMPLES = 4096
LOCAL_WORDS = 2048


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _prng_words(prng_seed: int, device) -> torch.Tensor:
    """The frozen 2048-word local-sample PRNG stream as an int32 device tensor."""
    words = np.random.default_rng(int(prng_seed)).integers(0, 2**32, LOCAL_WORDS, dtype=np.uint32)
    return torch.as_tensor(words.view("int32").copy(), device=device)


class DoSAPlusCore(Recovery):
    """One prepared ``(active, n)`` DoSA++ problem on one device.

    Parameters
    ----------
    device:
        CUDA device.
    heads:
        ``32`` or ``64``; selects ``seed5_v4``/``seed5_v2r``, the fused
        global/local focus kernel and the ``finish_h*``/``recovery_h*`` module.
    active:
        Real query rows. Rows are padded to ``rows = cdiv(active, 8) * 8``.
    n:
        Live key count (``n > 12288``).
    modules:
        Mapping returned by :func:`~.build.load_modules` for ``heads``.
    target, cap, prng_seed:
        Q4 2:2 filter target, exact-completion query cap and local-sample seed.
    record_width:
        Record5 byte width per row. Ignored when ``arena`` is given (the arena
        width is authoritative so every cached core shares one layout).
    arena, leaf_scratch:
        Optional :class:`~.arena.FixedScratchArena` / :class:`~.arena.LeafScratch`.
        With ``arena=None`` every buffer is a dedicated allocation.
    """

    seed = INDEX_SEED

    def __init__(self, device, *, heads: int, active: int, n: int, modules,
                 target: int = 12288, cap: int = 16384, prng_seed: int = 2027,
                 record_width: int | None = None, arena=None, leaf_scratch=None):
        heads, active, n = int(heads), int(active), int(n)
        if heads not in (32, 64):
            raise ValueError(f"DoSAPlusCore supports heads=32 or heads=64, got {heads}")
        if active <= 0:
            raise ValueError(f"DoSAPlusCore requires active > 0, got {active}")
        if n <= INDEX_SEED:
            raise ValueError(f"DoSAPlusCore requires n > {INDEX_SEED} (shorter rows use the native prefix), got {n}")
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.heads, self.active, self.n = heads, active, n
        self.filter_target, self.query_cap = int(target), int(cap)
        self.rows = _cdiv(active, 8) * 8
        self.nk = max(16384, _cdiv(n, 128) * 128)
        self.pool_pages, self.tasks = pool_bounds(self.rows, self.query_cap)
        self.scan_parts = optimal_scan_parts(n, active)
        self.arena = arena
        if arena is not None:
            if int(arena.heads) != heads or int(arena.cap) != self.query_cap:
                raise ValueError(
                    f"Arena (heads={arena.heads}, cap={arena.cap}) does not match core (heads={heads}, cap={cap})"
                )
            if self.rows > arena.max_rows or self.nk > arena.max_keys:
                raise ValueError(
                    f"Arena reservation ({arena.max_rows} rows, {arena.max_keys} keys) is smaller than "
                    f"the core ({self.rows} rows, {self.nk} keys)"
                )
            self.capacity = int(arena.record_width)
        else:
            if record_width is None:
                raise ValueError("record_width is required when no arena is attached")
            self.capacity = int(record_width)

        self.upstream = modules["upstream"]
        self.nofmad = modules["upstream_nofmad"]
        self.scan = modules["scan"]
        self.compactor = modules["compact"]
        self.finish = modules[f"finish_h{heads}"]
        self.conditional = self.publisher = self.leaf_producer = modules[f"recovery_h{heads}"]
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count

        # A short Q4 group fits one fixed pool slice. Require sufficient
        # Record5 room even for every suffix key, so merging never changes
        # the point at which an undersized record row would fail.
        # Each group occupies (nk - seed) int32 entries during merged
        # scoring. The unoccupied end of the pool can hold 16-bit IDs.
        width = TOPK + self.nk - self.seed
        used = self.rows // 4 * (self.nk - self.seed)
        self.merge_q4 = (self.nk <= 32768 and self.capacity >= width
                         and self.pool_pages * 128 >= used + self.rows * width // 2)
        self.seed_fn = self.upstream.seed5_v4 if heads == 32 else self.upstream.seed5_v2r

        self._allocate_core()
        if self.merge_q4:
            self.seed_fn = self.upstream.seed_fp32
            free = self.id_pool.view(-1)[used:used + self.rows * width // 2]
            self.values = free.view(torch.uint8).view(self.rows, 2 * width)
        self._allocate_filter(prng_seed)
        self._allocate_v7_meta()
        self._allocate_recovery(leaf_scratch)

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def _buffer(self, slot, shape, dtype, *, zero=False):
        """Arena view for ``slot`` when an arena is attached, else a dedicated tensor."""
        if self.arena is not None and slot is not None:
            return self.arena.view(slot, shape, dtype)
        return (torch.zeros if zero else torch.empty)(tuple(shape), dtype=dtype, device=self.device)

    def _empty(self, *shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _zeros(self, *shape, dtype=torch.float32):
        return torch.zeros(shape, dtype=dtype, device=self.device)

    def _allocate_core(self) -> None:
        """``CommonCore.bind`` + ``NativeCore.__init__`` geometry with ``glm/h64_pool_bounds``."""
        q, h, k = self.rows, self.heads, self.nk
        i32, f32 = torch.int32, torch.float32
        b = self._buffer
        # Query operands (arena-shared).
        self.q = b("q", (q, h, 128), torch.uint8)
        self.w = b("w", (q, h), f32)
        # Per-query metadata (dedicated).
        for name in ("starts", "ends", "error", "counts",
                     "solo_counts", "hint", "replay_work", "seed_end", "zero", "seed_error"):
            setattr(self, name, self._empty(q, dtype=i32))
        # ``attempted`` must be exactly (rows,) for emit_relaxed_count_v7.
        self.attempted = self._zeros(q, dtype=i32)
        self.zero.zero_()
        self.seed_end.fill_(self.seed)
        for name in ("seed_tau", "safe_tau", "tau"):
            setattr(self, name, self._empty(q))
        self.order = self._empty(q, dtype=torch.int64)
        self.query_tags = self._empty(q, dtype=i32)
        self.query_group_counts = self._empty(_cdiv(q, 128), 4, dtype=i32)
        self.common_counts = self._empty(q // 4, dtype=i32)
        self.budget4 = self._empty(q // 4, dtype=i32)
        self.budget4.fill_(20)
        for name in ("pool_head", "pool_status", "solo_n", "common_n", "live_nk"):
            setattr(self, name, self._zeros(1, dtype=i32))
        self.gain = self._zeros(3)
        # Phase A+B (arena phase_slab).
        self.keep_words = b("keep_words", (q // 4, (k - self.seed + 31) // 32, 4), i32)
        self.page_table = b("page_table", (q + q // 4, (k + 127) // 128), i32)
        self.id_pool = b("id_pool", (self.pool_pages, 128), i32)
        self.solo_tasks = b("solo_tasks", (self.tasks, 2), i32)
        self.common_tasks = b("common_tasks", (self.tasks, 2), i32)
        # Paged Record5 planes. In the merged layout the word plane stores FP32 scores.
        if not self.merge_q4:
            self.values = b("values", (q, self.capacity), torch.uint8)
        self.ids = b("ids", (q, self.capacity), i32)
        self.output = b("output", (q, TOPK), i32)
        self.ordered_output = b("ordered_output", (q, TOPK), i32)
        # Global proxy.
        self.fine = self._empty(q, 1, 128, dtype=torch.uint8)
        self.fw = self._empty(q, 4)
        self.calibration_scores = b("calibration_scores", (q, CALIBRATION_SAMPLES), f32)
        self.calibration_bits = b("calibration_bits", (q, CALIBRATION_SAMPLES), torch.int64)
        self.activation_rates = self._empty(q, h)
        self.samples = b("samples", (q, THRESHOLD_SAMPLES), f32)
        self.seed_lengths = self._empty(q, dtype=i32)
        # Record4/Record5 selection state; Phase C planes overlay phase_slab.
        r4 = SimpleNamespace()
        r4.epsilon = self._zeros(q)
        r4.status = self._empty(q, dtype=i32)
        r4.diag = self._empty(q, 5, dtype=i32)
        r4.boundary_ids = b("r4.boundary_ids", (q, 4096), i32)
        r4.boundary_counts = self._empty(q, dtype=i32)
        r4.temporary = b("r4.temporary", (q, 8192), f32)
        r4.temporary_ids = b("r4.temporary_ids", (q, 8192), i32)
        r4.temporary_counts = self._empty(q, dtype=i32)
        r4.done = self._empty(q, dtype=i32)
        r4.fi_lengths = self._empty(q, dtype=i32)
        r4.tau = self._empty(q)
        self.record4 = r4

    def _allocate_filter(self, prng_seed: int) -> None:
        """``RetainedHybridFilter.allocate`` (grouped030 + native_logical_relaxed) buffers."""
        q, h, n = self.rows, self.heads, self.n
        self.calibration_ids = sample_ids(n, CALIBRATION_SAMPLES, self.device)
        self.threshold_ids = sample_ids(n, THRESHOLD_SAMPLES, self.device)
        self.words = _prng_words(prng_seed, self.device)
        self.inverse = self._empty(self.nk, dtype=torch.int64)
        # Local sample planes: rows 0::4 and 1::4 must stay zero forever.
        self.local_scores = self._buffer("zero.scores", (q, LOCAL_WORDS), torch.float32, zero=True)
        self.local_bits = self._buffer("zero.bits", (q, LOCAL_WORDS), torch.int64, zero=True)
        self.rates = self._zeros(q * 4, h)
        self.local_fine = self._zeros(q * 4, 128, dtype=torch.uint8)
        self.local_scales = self._zeros(q * 4, 4)
        self.local_hints = self._zeros(q * 4, dtype=torch.int32)
        self.filter_error = self._zeros(1, dtype=torch.int32)
        self.identity_order = torch.arange(q, device=self.device, dtype=torch.int64)
        self.grouped_ids = self._empty(THRESHOLD_SAMPLES, dtype=torch.int64)
        self.grouped_logical = self._empty(THRESHOLD_SAMPLES, dtype=torch.int64)
        self.column_order = self._empty(THRESHOLD_SAMPLES, dtype=torch.int32)
        self.column_inverse = self._empty(THRESHOLD_SAMPLES, dtype=torch.int32)
        self.column_tags = self._empty(THRESHOLD_SAMPLES, dtype=torch.uint8)
        self.column_histogram = self._empty(1024, dtype=torch.int32)
        self.sample_k = self._empty(THRESHOLD_SAMPLES, 128, dtype=torch.uint8)
        self.sample_scale = self._empty(THRESHOLD_SAMPLES)
        self.scan_padded = _cdiv(q, 128) * 128
        self.scan_fine = self._empty(self.scan_padded * 8, 128, dtype=torch.uint8)
        self.scan_tau = self._empty(self.scan_padded * 8)

    def _allocate_v7_meta(self) -> None:
        """``ensure_v7_meta_bufs``: dedicated slots, never inside ``phase_slab``."""
        max_tiles = (self.nk + 127) // 128
        max_words = (self.nk - self.seed + 31) // 32
        b = self._buffer
        self.v7_phys32 = b("v7_phys32", (max_tiles * 128,), torch.int32)
        self.v7_kmeta = b("v7_kmeta", (max_tiles * 4, 4), torch.int32)
        self.v7_spec_list = b("v7_spec_list", (max_words + 4,), torch.int32)
        self.v7_spec_cnt = b("v7_spec_cnt", (1,), torch.int32)
        self.v7_first_elig = b("v7_first_elig", (1,), torch.int32)

    def _allocate_recovery(self, leaf_scratch) -> None:
        """``NativeCore`` recovery state, replay planes from the arena when attached."""
        self.init_recovery_state()
        self.replay_batch = min(self.rows, REPLAY_BATCH)
        self.replay_scores = self._buffer("replay_scores", (self.replay_batch, self.nk), torch.float32)
        self.replay_counts = self._empty(self.replay_batch, dtype=torch.int32)
        self.cold_runs = self._zeros(1, dtype=torch.int32)
        self.recovery_logical_nk = self.live_nk
        self.call_signature = None
        self.leaf_selectors = build_leaf_selectors(
            self.rows, self.nk, self.device, self.conditional, scratch=leaf_scratch
        )

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------

    def _prologue(self) -> None:
        self.upstream.clear_live_table_v2(
            self.page_table, self.live_nk, self.filter_error, self.gain,
            self.pool_head, self.pool_status, self.solo_n, self.common_n,
            self.solo_counts, self.common_counts, self.error, self.seed_error, self.replay_work,
            self.attempted, self.nk, self.seed,
        )

    def _seed(self, q_view, pk, ps) -> None:
        """Exact HOT seed: unpadded deep_gemm logits over the 12288 HOT keys + seed5."""
        seed_logits = deep_gemm.fp8_fp4_mqa_logits(
            (q_view, None), (pk[:self.seed], ps[:self.seed]), self.w, self.zero, self.seed_end,
            clean_logits=False,
        )
        self.seed_fn(
            seed_logits, self.values, self.ids, self.counts, self.seed_tau, self.safe_tau,
            self.starts, self.ends, self.seed_lengths, self.seed_error, self.live_nk, self.nk, self.seed,
        )
        del seed_logits

    def _global_local_focus(self, k_u8, ps) -> None:
        q_rows, h = self.rows, self.heads
        q_u8 = self.q.view(torch.uint8)
        if h == 32:
            # Global half: fused TMA sample + focus pack (-fmad=false build).
            self.nofmad.global_focus_fused(
                q_u8, self.w, k_u8, ps, self.starts, self.ends, self.live_nk,
                self.calibration_ids, self.activation_rates, self.fine.view(torch.uint8), self.fw,
                self.hint, self.filter_error, None, None, q_rows, h, self.nk, False, False,
            )
            # Local half: rows 2::4 and 3::4 only (BN=128, TILES=16 -> one job per row pair).
            local_jobs = (q_rows // 2) * (LOCAL_WORDS // (128 * 16))
            local_sample_sm100_v3[(local_jobs,)](
                self.q, self.w, k_u8, ps, self.inverse, self.ends,
                self.local_scores, self.local_bits, self.words,
                H=h, BN=128, TILES=16, GROUP=16, STAGES=3, USE_DOT_DIFF=False,
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )
            self.upstream.focus_pack_v2(
                self.local_scores, self.local_bits, self.rates, self.q, self.w,
                self.local_fine, self.local_scales, self.local_hints, self.ends, self.filter_error,
                q_rows, h, True,
            )
        else:
            # Global half: rows 0::4 and 1::4 sampled, then focus pack.
            global_sample_sm100_v3[(q_rows // 4,)](
                self.q, self.w, k_u8, ps, self.starts, self.ends, self.live_nk,
                self.calibration_ids, self.calibration_scores, self.calibration_bits,
                NQ=q_rows, CAPACITY=self.nk, H=h, STAGES=2, USE_DOT_DIFF=True,
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )
            self.upstream.focus_pack_v2(
                self.calibration_scores, self.calibration_bits, self.activation_rates,
                self.q, self.w, self.fine, self.fw, self.hint, self.ends, self.filter_error,
                q_rows, h, False,
            )
            # Local half: fused TMA sample + focus pack (-fmad=false build).
            self.nofmad.local_focus_fused(
                q_u8, self.w, k_u8, ps, self.inverse, self.ends, self.words,
                self.rates, self.local_fine.view(torch.uint8), self.local_scales, self.local_hints,
                self.filter_error, None, None, q_rows, h, False, False,
            )

    def _threshold_samples(self, k_u8, ps, permutation) -> None:
        """Coarse 8-bin grouping of the 4096 threshold samples + grouped segment scoring."""
        tag_sample_columns[(128,)](
            permutation, self.threshold_ids, self.live_nk, self.column_tags, self.column_histogram,
            CAPACITY=self.nk, DENSE_SOURCE=False, BINS=8, num_warps=1, enable_fp_fusion=False,
        )
        prefix_sample_bins[(1,)](self.column_histogram, BINS=8, num_warps=4, enable_fp_fusion=False)
        cache_grouped_samples[(32,)](
            k_u8, ps, permutation, self.threshold_ids, self.column_tags, self.column_histogram,
            self.grouped_ids, self.grouped_logical, self.column_order, self.column_inverse,
            self.sample_k, self.sample_scale, DENSE_SOURCE=False, num_warps=4, enable_fp_fusion=False,
        )
        q_rows = self.rows
        self.nofmad.grouped_segment_sm100(
            self.fine.view(torch.uint8), self.fw, self.local_fine.view(torch.uint8), self.local_scales,
            self.sample_k.view(torch.uint8), self.sample_scale, self.grouped_logical,
            self.identity_order, self.ends, self.samples, self.samples,
            None, None, q_rows, q_rows, 0, False, THRESHOLD_SAMPLES, False,
        )

    def _rank_scan_compact(self, k_u8, ps) -> None:
        self.upstream.rank_pack_v2b(
            self.samples, self.grouped_ids, self.starts, self.ends, self.live_nk, self.tau,
            self.fine, self.fw, self.local_fine, self.local_scales, self.scan_fine, self.scan_tau,
            self.keep_words, self.rows, self.scan_padded, self.filter_target, self.nk,
        )
        # Counted scan v7: precompute tile metadata, then scan.
        self.upstream.v7_tile_meta(
            self.inverse, self.live_nk, int(k_u8.size(0)), self.v7_phys32, self.v7_kmeta,
            self.v7_spec_list, self.v7_spec_cnt, self.v7_first_elig, self.sms,
        )
        self.scan.emit_relaxed_count_v7(
            self.scan_fine, self.scan_tau, k_u8, ps, self.inverse, self.starts, self.ends,
            self.live_nk, self.gain, self.keep_words, self.error, self.scan_parts, 2,
            self.attempted, self.v7_phys32, self.v7_kmeta, self.v7_first_elig,
        )
        compact = self.compactor.compact_merged if self.merge_q4 else self.compactor.compact_v5
        compact(
            [self.solo_counts, self.solo_tasks, self.solo_n,
             self.common_counts, self.common_tasks, self.common_n],
            self.id_pool, self.page_table, self.pool_head, self.pool_status,
            self.error, self.keep_words, self.budget4, self.seed, self.nk,
            self.starts, self.ends, self.live_nk, self.gain, self.attempted, self.query_cap,
        )

    def _filter_scan_compact(self, pk, ps, permutation) -> None:
        k_u8 = pk.view(torch.uint8)
        self.upstream.inv_and_key_health(permutation, self.inverse, k_u8, ps, self.live_nk, self.gain, self.nk)
        self._global_local_focus(k_u8, ps)
        self._threshold_samples(k_u8, ps, permutation)
        self._rank_scan_compact(k_u8, ps)

    def _exact_completion(self, q_view, pk, ps) -> None:
        f, r4 = self.finish, self.record4
        if self.merge_q4:
            # The short compactor repurposes solo_tasks for union lengths,
            # job count, persistent cursor and packets per job.
            groups = self.rows // 4
            scratch = self.solo_tasks.view(-1)
            f.exact_merged(
                q_view, pk, ps, self.w, self.safe_tau, self.id_pool, scratch[:groups], self.common_tasks,
                scratch[groups:groups+3], self.values, self.ids, self.counts, 0, self.sms, self.page_table[self.rows:],
                self.pool_pages, self.starts, self.ends, self.error, self.live_nk, self.seed,
            )
            f.short_topk(self.ids, self.values, self.counts, self.safe_tau, self.error,
                         self.pool_status, self.ordered_output)
            return
        f.exact_solo(
            q_view, pk, ps, self.w, self.safe_tau, self.id_pool, self.solo_counts, self.solo_tasks, self.solo_n,
            self.values, self.ids, self.counts, 0, self.sms, self.page_table[:self.rows], self.pool_pages,
            self.starts, self.ends, self.error, self.live_nk, self.seed,
        )
        f.exact_common(
            q_view, pk, ps, self.w, self.safe_tau, self.id_pool, self.common_counts, self.common_tasks,
            self.common_n, self.values, self.ids, self.counts, 0, self.sms, self.page_table[self.rows:],
            self.pool_pages, self.starts, self.ends, self.error, self.live_nk, self.seed,
        )
        # Phase A+B buffers are dead from here on; select_dense5 starts Phase C.
        f.select_dense5(
            self.values, self.ids, self.counts, self.starts, self.ends, r4.epsilon, self.pool_status, self.error,
            self.ordered_output, r4.status, r4.diag, r4.boundary_ids, r4.boundary_counts,
            r4.temporary, r4.temporary_ids, r4.temporary_counts, r4.done, self.nk,
        )
        f.complete_fused(
            q_view, pk, ps, self.w, r4.boundary_ids, r4.boundary_counts, r4.diag, self.starts, self.ends,
            self.error, self.ordered_output, r4.temporary, r4.temporary_ids, r4.temporary_counts,
            r4.fi_lengths, r4.tau,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def run(self, pk, ps, permutation, logical_output=None, *, eager_gate: bool, use_two_stream: bool = False):
        """Run the full ``v8_fair`` pipeline and publish logical Top-2048 ids.

        ``pk``/``ps``/``permutation`` are the HOT-permuted keys, scales and
        physical->logical map of length ``nk``; ``logical_output`` is the
        ``(active, 2048)`` destination. Omit it to defer publication. ``eager_gate=True`` runs recovery only
        when any row failed (one host readback); otherwise recovery follows the
        captured conditional graph or, before capture, runs unconditionally so
        every cold variant is loaded before ``prepare_cold_graph``.
        """
        self._prologue()
        q_view = self.q.view(torch.float8_e4m3fn)
        if use_two_stream:
            main = torch.cuda.current_stream(self.device)
            s_stream, f_stream, _, fork, join_seed, join_filter = get_dev_sync(self.device)
            fork.record(main)
            s_stream.wait_event(fork)
            f_stream.wait_event(fork)
            with torch.cuda.stream(s_stream):
                self._seed(q_view, pk, ps)
                join_seed.record(s_stream)
            with torch.cuda.stream(f_stream):
                self._filter_scan_compact(pk, ps, permutation)
                join_filter.record(f_stream)
            main.wait_event(join_seed)
            main.wait_event(join_filter)
        else:
            self._seed(q_view, pk, ps)
            self._filter_scan_compact(pk, ps, permutation)
        self.upstream.merge_seed_error(self.error, self.seed_error, self.filter_error, self.counts)
        self._exact_completion(q_view, pk, ps)
        self.cold_args = (q_view, pk, ps)
        self.call_signature = (self.rows, pk.data_ptr(), ps.data_ptr())
        self.dispatch_recovery(eager_gate=eager_gate)
        if logical_output is not None:
            return self.publish(permutation, logical_output)

    def publish(self, permutation, logical_output):
        """Map ordered physical IDs after both normal and recovered rows are ready."""
        dual_publish(
            self.ordered_output, self.output, self.order, self.error, permutation, logical_output,
            self.rows, TOPK, real=self.active, block=512,
        )
        return logical_output

    def dispatch_recovery(self, *, eager_gate: bool = False) -> None:
        """``v8_fair`` recovery dispatch.

        * ``eager_gate``: ``if bool(error.any()): recovery_body()``.
        * Captured body matching this call: conditional attach while capturing,
          ``dispatch_graph.replay()`` otherwise.
        * No matching body yet (graph-mode warm call): unconditional body.
        """
        if eager_gate:
            if bool(self.error.any()):
                self.recovery_body()
        elif self.cold_graph is not None and self.call_signature == self.cold_signature:
            if torch.cuda.is_current_stream_capturing():
                self.attach_conditional()
            else:
                self.dispatch_graph.replay()
        else:
            self.recovery_body()

    # ------------------------------------------------------------------
    # Lifetime and diagnostics
    # ------------------------------------------------------------------

    def release(self) -> None:
        """Drop recovery graphs and operand leases (caller waits for last use first)."""
        self.reset_recovery_graphs()
        self.cold_args = None
        self.call_signature = None
        self.leaf_selectors = {}

    def check_invariants(self, logical_output, real_ends, arena=None) -> bool:
        """Raise ``AssertionError`` unless the last published result is legal.

        Checks valid counts (``min(end, 2048)``), causal bounds, uniqueness,
        zero non-finite key gain, zero unrecovered rows and, when ``arena`` is
        given (defaults to the attached one), ``arena.zero_rows_intact()``.
        Performs host readbacks; never call it inside a timed region.
        """
        out = logical_output[:self.active]
        ends = real_ends[:self.active].to(device=out.device)
        if out.shape != (self.active, TOPK) or ends.shape != (self.active,):
            raise AssertionError(f"Unexpected shapes out={tuple(out.shape)} ends={tuple(ends.shape)}")
        valid = out >= 0
        if not torch.equal(valid.sum(1), ends.clamp(max=TOPK).long()):
            raise AssertionError("Final count mismatch")
        if not bool(((out < ends[:, None]) | ~valid).all()):
            raise AssertionError("Causal leakage")
        ordered = out.sort(1).values
        if bool(((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()):
            raise AssertionError("Duplicate candidate")
        if bool(self.gain[1:].view(torch.int32).any()):
            raise AssertionError("Nonfinite native operands")
        unrecovered = (self.error != 0) & (self.replay_work == 0)
        if bool(unrecovered.any()):
            raise AssertionError("Unrecovered native selector error")
        arena = self.arena if arena is None else arena
        if arena is not None and not arena.zero_rows_intact():
            raise AssertionError("Arena zero rows were overwritten")
        return True

    verify_state = check_invariants
