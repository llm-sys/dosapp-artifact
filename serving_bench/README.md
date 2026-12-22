# Figure 4 · Serving latency

After [setup](../SETUP.md), set `TEXT` to a UTF-8 corpus. Use [Project Gutenberg](https://www.gutenberg.org/) for GLM and [SQLite](https://sqlite.org/src/) for dots3 and DeepSeek. Run `./run.sh prepare` on node 0.

| Sweep | Both nodes | Node 0 client |
|---|---|---|
| Context length | `./run.sh serve` | `./run.sh ttft` |
| Chunk size at 1M | `./run.sh serve` | `./run.sh ttft --lengths 1048569 --methods lisa hisa dosapp` |
| Full indexer | `./run.sh serve --exact-length` | `./run.sh indexer` |
| DeepSeek budget ablation | `./run.sh serve` | `./run.sh ttft --lengths 1048569 --methods dosapp --target 6000` |

Use 16K chunks for the context and budget sweeps. For the other sweeps restart with `CHUNK` set to 4096, 8192, 16384 and 32768 on server and client.

TTFT is the median of three uncached requests after one warmup, from HTTP POST to the first streamed token. Full-indexer latency takes the slowest rank per repetition, the median per layer, then the mean across index-producing layers.
