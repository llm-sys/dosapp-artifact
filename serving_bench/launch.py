"""Start one node of the two-node SGLang measurement server."""

import argparse
import os
import sys
from pathlib import Path

from protocol import CHUNKS, MODELS

HERE = Path(__file__).resolve().parent


def server_args(a):
    options = [
        "--model-path", a.model_path, "--tp-size", "8", "--ep-size", "8",
        "--nnodes", "2", "--node-rank", str(a.node_rank),
        "--dist-init-addr", a.dist_init_addr, "--host", a.host, "--port", str(a.port),
        "--chunked-prefill-size", str(a.chunk), "--max-prefill-tokens", str(a.chunk),
        "--max-running-requests", "1", "--kv-cache-dtype", a.kv_cache_dtype,
        "--stream-interval", "1", "--disable-radix-cache", "--disable-overlap-schedule",
        "--cuda-graph-backend-prefill", "disabled", "--cuda-graph-backend-decode", "disabled",
        "--watchdog-timeout", "3600", "--random-seed", "166125291",
    ]
    if a.model == "dots3":
        options += [
            "--language-only", "--attention-backend", "fa4", "--dtype", "bfloat16",
            "--page-size", "64", "--swa-full-tokens-ratio", "0.08",
            "--moe-a2a-backend", "deepep", "--moe-runner-backend", "deep_gemm",
            "--moe-dense-tp-size", "1", "--disable-shared-experts-fusion", "--deepep-mode", "auto",
            "--mem-fraction-static", "0.80", "--context-length", "1048704",
            "--max-total-tokens", "1114112", "--json-model-override-args",
            '{"max_position_embeddings":1048704}',
        ]
    else:
        options += [
            "--model-impl", "sglang", "--dtype", "auto", "--quantization", "fp8",
            "--attention-backend", "dsa", "--dsa-topk-backend", "sgl-kernel",
            "--moe-runner-backend", "flashinfer_trtllm", "--moe-a2a-backend", "none",
            "--mem-fraction-static", "0.92" if a.model == "glm" else "0.849",
            "--context-length", "1048704" if a.exact_length else "1048576",
            "--max-total-tokens", "1048704" if a.model == "glm" and not a.exact_length else "1081344",
        ]
        if a.kv_cache_dtype == "fp8_e4m3":
            options += ["--dsa-prefill-backend", "trtllm", "--dsa-decode-backend", "trtllm"]
    return options


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--node-rank", type=int, choices=[0, 1], required=True)
    p.add_argument("--dist-init-addr", required=True, help="Rendezvous HOST:PORT")
    p.add_argument("--chunk", type=int, choices=(2048, *CHUNKS), default=16384)
    p.add_argument("--quality", action="store_true", help="Use the quality defaults with BF16 KV")
    p.add_argument("--kv-cache-dtype", choices=("fp8_e4m3", "bfloat16"))
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--exact-length", action="store_true", help="Allow generation after 1,048,576 input tokens")
    p.add_argument("--observer", default="", help="Optional native quality callback as module:function")
    p.add_argument("--capture-layer", type=int, help="Defaults to the last index-producing layer")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="Additional SGLang options after --")
    args = p.parse_args()
    if args.quality and not args.observer:
        args.observer = "quality_bench.observe:observe"
    if args.kv_cache_dtype is None:
        args.kv_cache_dtype = "bfloat16" if args.quality or args.observer else "fp8_e4m3"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    paths = [str(HERE / "worker"), str(HERE.parent)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update(
        PYTHONPATH=os.pathsep.join(paths),
        DOSAPP_BENCH_DIR=str(args.work_dir.resolve()), DOSAPP_MODEL=args.model,
        DOSAPP_CHUNK=str(args.chunk), DOSAPP_OBSERVER=args.observer,
        DOSAPP_CAPTURE_LAYER=str(args.capture_layer if args.capture_layer is not None else MODELS[args.model][2]),
        SGLANG_DSA_FUSE_TOPK="0", SGLANG_DSA_TOPK_BROADCAST="0", SGLANG_DOSA_MODE="off",
        SGLANG_DOSA_PLUSPLUS="0", SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1",
        SGLANG_ENABLE_JIT_DEEPGEMM="1", SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD="8192",
        SGLANG_MAX_KV_CHUNK_CAPACITY="8192",
        SGLANG_SWA_EVICTION_INTERVAL="32768" if args.model == "dots3" else "16384",
    )
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    cmd = [sys.executable, "-m", "sglang.launch_server", *server_args(args), *extra]
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
