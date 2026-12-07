#!/usr/bin/env bash
# Measures prompt-processing and generation speed of a running llama-server
# using a realistic coding prompt (thinking off, 400 tokens).
# usage: bench.sh [port] [runs]
set -euo pipefail

PORT=${1:-8080}
RUNS=${2:-3}
PROMPT='Write a Python module that loads a CSV of sales records, cleans missing values, computes monthly revenue per region, and plots the result with matplotlib. Include type hints, docstrings and a short explanation of design choices.'

for _ in $(seq 1 "$RUNS"); do
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "$(jq -n --arg p "$PROMPT" '{messages:[{role:"user",content:$p}], max_tokens:400,
          temperature:0.7, top_p:0.8, top_k:20, chat_template_kwargs:{enable_thinking:false}, cache_prompt:false}')" \
  | jq -r '.timings | "pp: \(.prompt_n) tok @ \(.prompt_per_second|floor) t/s   tg: \(.predicted_n) tok @ \(.predicted_per_second*100|floor/100) t/s" + (if .draft_n then "   draft accept: \(.draft_n_accepted)/\(.draft_n)" else "" end)'
done
