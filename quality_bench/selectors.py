"""Reference selectors for query-allocation studies and matched-trajectory recall.

These routines work on a real chunk with logical key indices. They never run
inside the timed selector or TTFT benchmarks.
"""
from functools import lru_cache

import numpy as np
import torch


K = 2048
SEED = 12288
CAP = 16384


def rank(scores, k=K):
    return scores.topk(min(k, scores.shape[-1]), sorted=False).indices


def head_scores(q, w, keys):
    return (torch.relu(q @ keys.T) * w[:, None]).sum(0)


def fit(q, w, probes):
    dots = q @ probes.T
    scores = (dots.relu() * w[:, None]).sum(0)
    cut = scores.topk((len(probes) + 49) // 50).values[-1]
    rates = (dots[:, scores >= cut] > 0).float().mean(-1)
    vector = (w * rates) @ q
    scale = vector.abs().max() / 448
    scale = torch.where(scale > 0, scale, 1.0)
    return (vector / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


def cutoff(sample, target, length):
    lo, hi = sample.aminmax()
    step = ((hi - lo) / 512).clamp_min(1e-10)
    bins = ((sample - lo) / step).long().clamp(0, 511)
    hist = torch.bincount(bins, minlength=512)
    count = hist.cumsum(0)
    wanted = min(len(sample), max(1.0, target * 4096 / length))
    threshold = len(sample) - wanted
    slot = torch.searchsorted(count, threshold)
    fraction = (threshold - count[slot] + hist[slot]) / hist[slot].clamp_min(1)
    return lo + (slot + fraction.clamp(0, 1)) * step


@lru_cache(None)
def jitter(device):
    words = np.random.default_rng(2027).integers(0, 2**32, K, dtype=np.uint32)
    return torch.as_tensor(words.astype(np.int64), device=device)


def seed_order(n, previous, device):
    order = torch.arange(n, device=device)
    if n > SEED and previous is not None and previous.shape[0]:
        ids = previous[-1536:].long().flatten()
        votes = torch.bincount(ids[ids >= 0], minlength=n)
        hot = votes.argsort(descending=True, stable=True)[:SEED]
        holes = torch.ones(SEED, dtype=torch.bool, device=device)
        holes[hot[hot < SEED]] = False
        src = holes.nonzero().flatten()
        dst = hot[hot >= SEED].sort().values
        order[src], order[dst] = dst, src
    return order


def propose(q, w, keys, order, end, local, target):
    if end <= SEED:
        return order[:0]
    n = len(keys)
    device = q.device
    if local:
        edges = torch.arange(K + 1, device=device) * end // K
        probes = edges[:-1] + ((jitter(device) * edges.diff()) >> 32)
        parts = []
        for b in range(4):
            direction = fit(q, w, keys[probes[b * 512:(b + 1) * 512]])
            parts.append(keys[b * end // 4:(b + 1) * end // 4] @ direction)
        scores = torch.cat(parts)
    else:
        probes = order[torch.arange(512, device=device) * (n - 1) // 511]
        direction = fit(q, w, keys[probes[probes < end]])
        scores = keys[:end] @ direction

    sample = order[torch.arange(4096, device=device) * (n - 1) // 4095]
    theta = cutoff(scores[sample[sample < end]], target, n)
    visible = order[SEED:]
    visible = visible[visible < end]
    hits = visible[scores[visible] >= theta]
    if len(hits) > CAP:
        # Keep j exactly when floor((j+1) * CAP / P) increases.
        pos = torch.arange(1, CAP + 1, device=device)
        hits = hits[(pos * len(hits) - 1) // CAP]
    return hits


def groups(weights):
    heads = weights.shape[1]
    positives = (weights > 0).sum(1)
    tags = sum((positives * 16 > heads * t).int() for t in (7, 8, 10))
    return tags.argsort(stable=True).split(4)


def folded(q, w, keys, ends, previous, native, *, target, global_count, anchor=None):
    """Select the full chunk or only the group containing the requested real row."""
    if len(keys) <= SEED:
        return native.clone()
    order = seed_order(len(keys), previous if len(keys) - len(q) >= SEED else None, q.device)
    out = native.clone()
    batches = groups(w)
    if anchor is not None:
        order_rows = torch.cat(batches)
        i = int((order_rows == anchor).nonzero()[0, 0]) // 4
        batches = [batches[i]]
    for members in batches:
        rows = members.tolist()
        limits = ends[members].tolist()
        private = [propose(q[r], w[r], keys, order, end, i >= global_count, target)
                   for i, (r, end) in enumerate(zip(rows, limits))]
        boundary = min(limits)
        shared = torch.unique(torch.cat([ids[ids < boundary] for ids in private]))
        for r, end, ids in zip(rows, limits, private):
            if end <= SEED or (anchor is not None and r != anchor):
                continue
            pool = torch.cat([order[:SEED], shared, ids[ids >= boundary]])
            out[r] = pool[rank(head_scores(q[r], w[r], keys[pool]))].int()
        if anchor is not None:
            break
    return out


def resmisa(q, w, keys, ends, native, anchor=None):
    """One fused linear channel plus seven negative residual channels."""
    out = native.clone()
    block = 1024
    body = keys[:len(keys) // block * block].view(-1, block, keys.shape[1])
    low, high = body.aminmax(dim=1)
    rows = range(len(q)) if anchor is None else (anchor,)
    for i in rows:
        n = int(ends[i])
        if n <= K:
            continue
        x = q[i]
        count = n // block
        small, large = low[:count], high[:count]
        if n % block:
            a, b = keys[count * block:n].aminmax(dim=0)
            small = torch.cat([small, a[None]])
            large = torch.cat([large, b[None]])
        upper = (-x).relu() @ large.T - x.relu() @ small.T
        priority = upper.amax(1).clamp_min(0) * w[i].abs()
        keep = priority.argsort(descending=True, stable=True)[:7]
        scores = keys[:n] @ (w[i] @ x)
        scores += head_scores(-x[keep], w[i, keep], keys[:n])
        out[i] = rank(scores).int()
    return out


def anchor_baselines(q, w, keys, visible):
    """Evaluate the final query only. HiSA always keeps its partial tail block."""
    k = keys[:visible]
    linear = rank(k @ (w @ q), 8192)
    blocks = len(k) // 8
    pooled = k[:8 * blocks].reshape(blocks, 8, -1).mean(1)
    scores = head_scores(q, w, pooled)
    scores[0] = torch.inf
    if len(k) % 8:
        scores = torch.cat((scores, scores.new_tensor([torch.inf])))
    scores[-1] = torch.inf
    ids = (rank(scores, 1024)[:, None] * 8 + torch.arange(8, device=q.device)).flatten()
    results = {}
    for name, pool in [('lisa', linear), ('hisa', ids[ids < visible])]:
        results[name] = pool[rank(head_scores(q, w, k[pool]))].int()
    return results
