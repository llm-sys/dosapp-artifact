# Retrieval and task quality

[Set up RULER](../SETUP.md#ruler) and launch `./run.sh serve --quality` on both nodes. Run the clients on node 0.

## RULER

| Comparison | Command |
|---|---|
| Native DSA and DoSA++ at 32K | `./run.sh quality --lengths 32768` |
| Figure 6 · All methods | `./run.sh recall` |
| Table 1 · Task scores | `./run.sh ruler` |
| Table 2 · Query allocation | `./run.sh allocation` |
| §5.4 · Scores by budget | `./run.sh ablation` |

Use 100 prompts per task across 13 tasks. Lengths double from 32K to 1M, ending at 512K for dots3. DoSA++ targets 6,000 proposals at 32K and 12,288 above. The [observer](observe.py) measures set and attention mass recall at the first question word on the native trajectory.

For allocation and budget sweeps, use 20 prompts per task and restart with `CHUNK=2048` for GLM and dots3 or `CHUNK=16384` for DeepSeek.

To replay your own inputs, pass `--ruler-inputs DIR`. Each line of `DIR/<model>/<length>.jsonl` contains `task`, `sample_id`, `input_ids`, `gold`, `answer_stem` and zero-based `question_position`.

## LongBench v2 and SWE-bench Verified

Evaluate GLM and dots3. Set `LONGBENCH_PROMPT` to the [direct-answer template](https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot.txt) and run `./run.sh longbench`. The client loads the [public split](https://huggingface.co/datasets/THUDM/LongBench-v2) and averages five runs for dots3.

Follow the [SWE-bench instructions](swe/) for issue resolution and trajectory replay.
