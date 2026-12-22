# DoSA++ selectors

| Experiment | Implementation |
|---|---|
| 32K–64K selector | [folded](src/folded/python/sglang/srt/layers/attention/dsa/dosa_plus) |
| 128K–1M selector | [long](src/long/python/sglang/srt/layers/attention/dsa/dosa_plus) |
| 32K serving | [ttft](ttft/python/sglang/srt/layers/attention/dsa/dosa_plus) |
| Longer requests and reference selector | [original](original/python/sglang/srt/layers/attention/dsa/dosa_plus) |

[selector.py](src/folded/python/sglang/srt/layers/attention/dsa/dosa_plus/selector.py) manages prefixes and history. [core.py](src/folded/python/sglang/srt/layers/attention/dsa/dosa_plus/core.py) schedules the [CUDA kernels](src/folded/python/sglang/kernels/jit/csrc/attention) for folding, scanning and shared refinement.
