"""Save single-request prefill operands from SGLang and load them for replay."""

from pathlib import Path

HEADS = {"glm": 32, "ds": 64, "dots3": 64}
CONTEXTS = (32768, 65536, 131072, 262144, 524288, 786432, 1048576)
CHUNKS = (4096, 8192, 16384, 32768)
HISTORY = 1536
TOTAL = CONTEXTS[-1]
POOL_ROWS = CHUNKS[-1] + HISTORY


def _check(packet, model, nominal):
    import torch

    q, k = packet["q"], packet["k"]
    rows, n = len(q), len(k)
    if packet.get("model", model) != model or packet.get("nominal", nominal) != nominal:
        raise ValueError("The capture metadata does not match its model and context.")
    if not 0 < rows <= n or not nominal - 4096 <= n <= nominal:
        raise ValueError(f"Invalid capture length for {model}/{nominal}.pt: rows={rows}, keys={n}")
    for name, shape, dtype in (
        ("q", (rows, HEADS[model], 128), torch.float8_e4m3fn),
        ("weights", (rows, HEADS[model]), torch.float32),
        ("k", (n, 128), torch.float8_e4m3fn),
        ("scales", (n,), torch.float32),
    ):
        value = packet[name]
        if tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError(f"{name} must have shape {shape} and dtype {dtype}.")
    if "ends" in packet:
        expected = torch.arange(n - rows + 1, n + 1, dtype=torch.int32)
        if not torch.equal(packet["ends"], expected):
            raise ValueError("Capture requires one contiguous causal request ending at the final key.")


def save_prefill(directory, model, q, weights, ends, *, layer, n, gather,
                 nominal=None, overwrite=False):
    """Call on the selected layer of the last native prefill chunk, outside timing.

    The caller identifies the request and layer. Only global rank zero saves.
    gather() returns SGLang's current (key bytes, scale bytes) in logical order.
    """
    import torch

    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return None
    n = int(n)
    if nominal is None:
        nominal = next((size for size in CONTEXTS if size >= n), None)
    if nominal not in CONTEXTS or model not in HEADS:
        raise ValueError(f"Unsupported capture model or context: {model}, {nominal}")
    path = Path(directory) / model / f"{nominal}.pt"
    key, scale = gather()
    if key.dtype not in (torch.uint8, torch.float8_e4m3fn) or scale.dtype not in (torch.uint8, torch.float32):
        raise TypeError("Expected E4M3 keys and FP32 scales, or the corresponding byte views.")

    def host(x):
        # Own exactly the selected slice. Saving a view could include other requests.
        return x.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)

    packet = {
        "model": model, "nominal": int(nominal), "layer": int(layer),
        "q": host(q), "weights": host(weights.reshape(len(q), HEADS[model]).float()),
        "k": host(key.contiguous().view(torch.float8_e4m3fn).reshape(n, 128)),
        "scales": host(scale.contiguous().view(torch.float32).reshape(n)),
        "ends": host(ends.reshape(len(q)).int()),
    }
    _check(packet, model, nominal)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb" if overwrite else "xb") as stream:
        torch.save(packet, stream)
    return path


def load_prefill(directory, model, context, device):
    """Load one tensor-only packet, preparing the shared query pool and key prefix."""
    import torch

    nominal = context
    folder = Path(directory) / model
    if context < 131072 and not (folder / f"{context}.pt").is_file():
        nominal = 131072
    path = folder / f"{nominal}.pt"
    packet = torch.load(path, map_location="cpu", weights_only=True)
    _check(packet, model, nominal)
    q, w, k, scales = (packet[name] for name in ("q", "weights", "k", "scales"))
    meta = {"nominal": nominal, "rows": len(q), "keys": len(k), "layer": packet.get("layer")}
    # Match the original replay's suffix of a cyclic query pool.
    repeats = (POOL_ROWS + len(q) - 1) // len(q)
    if repeats > 1:
        q = q.repeat(repeats, 1, 1)
        w = w.repeat(repeats, 1)
    missing = context - len(k)
    if missing > 0:
        k = torch.cat((k[:missing], k))
        scales = torch.cat((scales[:missing], scales))
    return (q[-POOL_ROWS:].contiguous().to(device), w[-POOL_ROWS:].contiguous().to(device),
            k[:context].contiguous().to(device), scales[:context].contiguous().to(device), meta)
