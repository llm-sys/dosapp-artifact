# Figure 5 · Single-device indexer

[Prepare the corpus](../serving_bench/). Set `CHUNK=32768` for GLM or `CHUNK=16384` for dots3 and DeepSeek. Launch on both nodes, then capture on node 0.

```sh
./run.sh serve --exact-length
./run.sh capture --lengths 131072 262144 524288 786432 1048576
```

Stop the server and replay on one device. Repeat for each model.

```sh
./run.sh kernel
./run.sh report
```

[Capture](capture.py) saves the last index-producing layer's FP8 queries and keys, FP32 weights and scales, and causal endpoints in `$WORK/captures/$MODEL/`. The two short lengths use prefixes of the 128K capture.

| Context | Proposals | Warmups | Timed calls |
|---|---:|---:|---:|
| 32K | 6,000 | 5 | 47 |
| 64K | 12,288 | 5 | 47 |
| 128K–1M | 12,288 | 4 | 15 |

CUDA events cover paged gathering, selection, output and history updates. Each method uses a paired native median. LISA† uses two warmups and five timed calls. Use `--methods folded` for DoSA++ alone.
