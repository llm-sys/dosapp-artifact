"""Adapter for the official LISA threshold selector with full-head reranking."""

from collections import OrderedDict

import torch
import triton
from lisa_indexer.kernels import threshold_status
from lisa_indexer.kernels.threshold import native, recovery, score
from lisa_indexer import PreparedFP8


class _Workspace(recovery.Workspace):
    """Keep a recovery graph per key extent on the same stable key allocation."""

    def __init__(self, rows, device, max_keys):
        super().__init__(rows, device, score.Budget(), max_keys)
        self.graphs = OrderedDict()

    def graph(self, prepared, n, debug):
        key = (int(n), prepared.keys.data_ptr(), prepared.key_scales.data_ptr(), bool(debug))
        if key in self.graphs:
            self.graphs.move_to_end(key)
        else:
            if len(self.graphs) >= 560:
                torch.cuda.current_stream(self.device).synchronize()
                self.graphs.popitem(last=False)
            self.graphs[key] = recovery.RecoveryGraph(self, prepared, int(n), bool(debug))
        return self.graphs[key]


class ThresholdSelector:
    """One serial caller per device. The returned IDs use logical key positions."""

    def __init__(self, max_keys=1 << 20):
        self.max_keys = max_keys
        self.workspaces = OrderedDict()
        self.keys = None

    def select(self, q, w, ends, *, n, gather, out):
        """Time the gather, stable-buffer copy, checked rerank and output together."""
        raw, scales = gather()
        return self.select_dense(q, w, ends, k=raw.view(torch.float8_e4m3fn).reshape(n, 128),
                                 scales=scales.view(torch.float32).reshape(n), out=out)

    def select_dense(self, q, w, ends, *, k, scales, out):
        """Use E4M3 q/k, effective FP32 weights/scales and causal int32 ends."""
        rows, n = len(q), len(k)
        if not 0 < rows <= n <= self.max_keys:
            raise ValueError("LISA requires 0 < query rows <= visible keys <= max_keys.")
        if self.keys is None:
            self.keys = torch.empty((self.max_keys, 128), dtype=k.dtype, device=q.device)
            self.scales = torch.empty(self.max_keys, dtype=torch.float32, device=q.device)
            self.starts = torch.zeros(8192, dtype=torch.int32, device=q.device)
        self.keys[:n].copy_(k)
        self.scales[:n].copy_(scales)
        q, w = q.contiguous(), w.reshape(rows, q.shape[1]).contiguous()
        for start in range(0, rows, 8192):
            stop = min(start + 8192, rows)
            size, extent = stop - start, n - rows + stop
            if size in self.workspaces:
                self.workspaces.move_to_end(size)
            else:
                # Retain a full slice and a tail. Agent prompts vary on every turn.
                if len(self.workspaces) >= 2:
                    torch.cuda.current_stream(q.device).synchronize()
                    self.workspaces.popitem(last=False)
                self.workspaces[size] = _Workspace(size, q.device, self.max_keys)
            data = PreparedFP8(q[start:stop], self.keys[:extent], self.scales[:extent], w[start:stop])
            result = native.checked(data, self.starts[:size], ends[start:stop],
                                    workspace=self.workspaces[size], max_n=self.max_keys)
            out[start:stop].copy_(result.indices)
            candidates = result.fast.candidates
            threshold_status[(triton.cdiv(size, 256),)](
                candidates.status, candidates.counts, ends[start:stop], size, 256, debug=True)
        return out
