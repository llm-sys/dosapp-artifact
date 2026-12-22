# Setup

Clone with Git to preserve relative links. Run commands from the repository root.

## Environment

| Component | Evaluation version |
|---|---|
| Linux toolchain | Python 3.12, C++20, nvcc 13.3 |
| SGLang | 0.5.18 with DSA, `Indexer._get_topk_ragged` and `GetKAndS` |
| PyTorch | 2.13.0 with CUDA 13.0 |
| FlashInfer | 0.6.17 |
| sgl-kernel / sgl-deep-gemm | 0.4.6.post1 / 0.1.5.post3 |

Use SGLang's Triton and Transformers packages, including the DeepGEMM and FlashInfer headers. Set `CUDA_HOME` to the toolkit. The [builder](implementation/src/folded/python/sglang/srt/layers/attention/dsa/dosa_plus/build.py) compiles extensions on first use.

```sh
python -m pip install -r requirements.txt
```

## Run settings

Serving uses two nodes with four devices each, TP8 and EP8. Set these variables on both nodes.

| Variable | Value |
|---|---|
| `MODEL` | `glm` (GLM-5.2), `dots3` (dots3-note Preview) or `ds` (DeepSeek-V3.2) |
| `CHECKPOINT` | Local model and tokenizer directory |
| `WORK` | Shared directory outside the checkout, same absolute path |
| `RANK` / `RENDEZVOUS` | Node rank 0 or 1 / common host:port |
| `CHUNK` | Prefill tokens per chunk, default 16384 |

Use DeepEP for dots3 and the long-context YaRN configuration for DeepSeek. The client defaults to `http://127.0.0.1:30000`. Override it with `URL`.

## RULER

On node 0, prepare the [RULER](https://github.com/NVIDIA/RULER) source corpus once.

```sh
python -m pip install datasets nltk scipy tenacity wonderwords pyyaml html2text tqdm
export RULER="$WORK/RULER"
git clone https://github.com/NVIDIA/RULER.git "$RULER"
git -C "$RULER" checkout db43f92ff634bbce1c33d1fb15858aec4bba509a
(cd "$RULER/scripts/data/synthetic/json" && python download_paulgraham_essay.py && bash download_qa_dataset.sh)
```

## Additional baselines

Install [LISA†](https://github.com/MuLabPKU/TransArch/tree/aca2fb33eb78c8c17b55d87b543a727f656d9008/LISA) and [HiSA](https://github.com/xuyufei-a/sglang_hisa/tree/e399d9f33fecfe50b90fa65e3e0da01ea1572f8f) on both nodes for the full comparison.

```sh
python -m pip install --no-deps "git+https://github.com/MuLabPKU/TransArch.git@aca2fb33eb78c8c17b55d87b543a727f656d9008#subdirectory=LISA"
python -m pip install tilelang==0.1.9
python serving_bench/fetch_hisa.py
```
