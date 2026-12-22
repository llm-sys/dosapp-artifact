# SWE-bench Verified

Use Docker and the [quality server](../). Install [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent/tree/v2.4.7) and the [evaluation harness](https://github.com/SWE-bench/SWE-bench/tree/v4.1.0).

```sh
python -m pip install mini-swe-agent==2.4.7 swebench==4.1.0 transformers
METHOD=native ./run.sh swe --record-turns
METHOD=dosapp ./run.sh swe
./run.sh turns
```

Repeat with `lisa`, `hisa`, `resmisa` and, for dots3, `cache2`. Each method runs independently on 500 issues. The harness writes `$WORK/swe/$MODEL/$METHOD/issues.csv`. Replay measures recall at the start and quartiles of native responses.
