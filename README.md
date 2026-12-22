# DoSA++: One Query, One Scan for Sparse Attention

DoSA++ screens each key with one dot product. Four queries share candidates and rerank them with all heads.

[Paper](https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attention) · [Setup](SETUP.md) · [Implementation](implementation/) · [Serving](serving_bench/) · [Kernel benchmark](kernel_bench/) · [Quality](quality_bench/) · [BibTeX](#citation) 

## Quick start

After [setup](SETUP.md), start the quality server on both nodes.

```sh
./run.sh serve --quality
```

On node 0, compare DoSA++ and native DSA on the same 32K RULER prompts.

```sh
./run.sh quality --lengths 32768
```

See `$WORK/report/ruler_pairs.csv` for task scores and `recall_means.csv` for retrieval fidelity.

## Reproduce the paper

| Section 5 | Run | Output |
|---|---|---|
| [Figure 4 · TTFT](serving_bench/) | `./run.sh ttft` | `figure4.pdf` |
| Full indexer | `./run.sh indexer` | `indexer_summary.csv` |
| [Figure 5 · Selector](kernel_bench/) | `./run.sh capture` then `./run.sh kernel` | `figure5.pdf` |
| [Figure 6 · Recall](quality_bench/) | `./run.sh recall` | `figure6.pdf` |
| Table 1 · Downstream tasks | `./run.sh ruler`, `./run.sh longbench`, [`./run.sh swe`](quality_bench/swe/) | `table1.csv` |
| Table 2 · Query allocation | `./run.sh allocation` | `table2.csv` |
| Budget ablation | `./run.sh ablation` | `ablation_scores.csv` |

Run [`./run.sh report`](report/) to build figures and tables from your measurements in `$WORK`.


## Paper figures

### Figure 4 · Time to first token

![Time to first token by context length and prefill chunk size](assets/fig4_ttft.png)

### Figure 5 · Single-device indexer

![Indexer speedup over native DSA by head count](assets/fig5_indexer_speedup.png)

### Figure 6 · Retrieval fidelity

![Set recall and mass recall relative to native DSA](assets/fig6_context_recall.png)


## Citation

```bibtex
@misc{2612.dosa-plus-plus-sparse-attention,
  title = {{DoSA++}: One Query, One Scan for Sparse Attention},
  author = {Taosong Fang and Zhixin Pan and Fanxu Meng},
  year = {2026},
  publisher = {alphaXiv},
  url = {https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attention},
}
```
