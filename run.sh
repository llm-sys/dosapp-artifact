#!/usr/bin/env bash
# All generated inputs, traces and reports stay in WORK.
set -eu
case ${1:-help} in
    help|-h|--help)
        echo 'Usage: ./run.sh prepare|serve|ttft|indexer|capture|kernel|quality|ruler|recall|longbench|allocation|ablation|swe|turns|report [options]'
        exit ;;
esac
action=$1
shift
root=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
: "${WORK:?Set WORK to your shared evaluation directory}"
if [[ $action == report ]]; then
    exec python -m report "$WORK" "$@"
fi
: "${MODEL:?Set MODEL to glm, dots3 or ds}"
chunk=${CHUNK:-16384}
input=${INPUT:-"$WORK/$MODEL/tokens.json"}
url=${URL:-http://127.0.0.1:30000}
client=(--work-dir "$WORK" --model "$MODEL" --url "$url")
case $action in
    prepare)
        exec python "$root/serving_bench/prepare.py" --tokenizer "$CHECKPOINT" --text "$TEXT" --output "$input" "$@" ;;
    serve)
        exec python "$root/serving_bench/launch.py" --work-dir "$WORK" --model "$MODEL" --chunk "$chunk" \
            --model-path "$CHECKPOINT" --node-rank "$RANK" --dist-init-addr "$RENDEZVOUS" "$@" ;;
    ttft|indexer|capture)
        exec python "$root/serving_bench/measure.py" "$action" "${client[@]}" --input "$input" --chunk "$chunk" "$@" ;;
    kernel)
        exec python -m kernel_bench.benchmark --captures "$WORK/captures" --models "$MODEL" \
            --methods folded,lisa --out "$WORK/kernel/$MODEL" "$@" ;;
    quality)
        for task in recall ruler; do
            python -m quality_bench.run "$task" "${client[@]}" --tokenizer "${CHECKPOINT:-.}" --paired "$@"
        done
        exec python -m report "$WORK" ;;
    ruler|recall|longbench|allocation|ablation)
        exec python -m quality_bench.run "$action" "${client[@]}" --tokenizer "${CHECKPOINT:-.}" "$@" ;;
    swe)
        exec python "$root/quality_bench/swe/run.py" "${client[@]}" --tokenizer "$CHECKPOINT" \
            --method "$METHOD" --out "$WORK/swe/$MODEL/$METHOD" "$@" ;;
    turns)
        exec python -m quality_bench.turns "${client[@]}" "$@" ;;
    *) echo "Unknown experiment $action" >&2; exit 2 ;;
esac
