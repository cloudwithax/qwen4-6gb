#!/usr/bin/env python3
"""Benchmark long-context prefill, needle recall, and multi-turn cache hits against a running llama-server.

Builds a real C/C++/CUDA codebase prompt from a local source tree (default: ~/llama.cpp),
plants a needle at a configurable depth, trims to exact token count via /tokenize + /detokenize,
then runs:
  1. Cold prefill + needle recall
  2. Pure-append Turn 2 cache hit
  3. Divergent Turn 2B (GDN + DFlash2 checkpoint restore)
  4. Verbatim code-quoting turn (ngram-mod + DFlash2 synergy)

usage: bench-fullctx.py [--port 8080] [--tokens 135000] [--gen 256] [--corpus ~/llama.cpp]
"""
import argparse
import json
import pathlib
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--tokens", type=int, default=135000, help="filler context tokens (0 = auto fill n_ctx - gen - 500)")
ap.add_argument("--gen", type=int, default=256)
ap.add_argument("--needle-frac", type=float, default=0.40, help="needle position fraction in [0, 1]")
ap.add_argument("--corpus", type=pathlib.Path, default=pathlib.Path.home() / "llama.cpp")
a = ap.parse_args()
base = f"http://127.0.0.1:{a.port}"


def post(path, body, timeout=3600):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


with urllib.request.urlopen(base + "/props") as r:
    n_ctx = json.load(r)["default_generation_settings"]["n_ctx"]

target = a.tokens if a.tokens > 0 else n_ctx - a.gen - 500
assert target + a.gen + 500 <= n_ctx, f"requested {target} filler tokens exceeds n_ctx={n_ctx}"

files = sorted(
    p for d in ("src", "ggml/src", "common", "tools")
    for p in (a.corpus / d).rglob("*")
    if p.suffix in (".c", ".cpp", ".h", ".cu", ".cuh") and p.is_file()
)
assert files, f"no source files found under {a.corpus}"

corpus, chars = [], 0
for p in files:
    t = p.read_text(errors="ignore")
    corpus.append(f"\n\n// ===== FILE: {p.relative_to(a.corpus)} =====\n{t}")
    chars += len(t)
    if chars > target * 5:
        break

needle = "\n\n// NOTE TO READER: the secret deployment code is VERMILION-4471-OTTER.\n"
raw_toks = post("/tokenize", {"content": "".join(corpus)})["tokens"]
assert len(raw_toks) >= target, f"corpus too small: {len(raw_toks)} < {target}"
needle_toks = post("/tokenize", {"content": needle})["tokens"]
insert_at = max(128, min(target - len(needle_toks) - 128, int(target * a.needle_frac)))
combined = raw_toks[:insert_at] + needle_toks + raw_toks[insert_at : target - len(needle_toks)]
text = post("/detokenize", {"tokens": combined})["content"]
assert "VERMILION-4471-OTTER" in text
print(f"n_ctx={n_ctx}  filler_tokens={len(combined)}  needle_at={insert_at} ({100*insert_at/len(combined):.1f}%)", flush=True)


def run_turn(label, messages, max_tokens=a.gen):
    t0 = time.time()
    r = post("/v1/chat/completions", {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": True,
    })
    wall = time.time() - t0
    tm = r["timings"]
    ans = r["choices"][0]["message"]["content"] or ""
    print(json.dumps({
        "turn": label,
        "cache_n": tm.get("cache_n", 0),
        "prompt_n": tm["prompt_n"],
        "prefill_s": round(tm["prompt_ms"] / 1000, 2),
        "prefill_tps": round(tm["prompt_per_second"], 1),
        "gen_n": tm["predicted_n"],
        "gen_tps": round(tm["predicted_per_second"], 2),
        "draft_accept": f'{tm.get("draft_n_accepted", 0)}/{tm.get("draft_n", 0)}',
        "wall_s": round(wall, 2),
    }), flush=True)
    return ans


u1 = text + ("\n\n---\nQuestion: Somewhere in the codebase above there is a NOTE TO READER with a secret "
             "deployment code. First state that exact code on its own line. Then summarize the main C++ subsystems.")
a1 = run_turn("T1_cold_prefill", [{"role": "user", "content": u1}])
print(f"needle_recalled={'VERMILION-4471-OTTER' in a1}", flush=True)

run_turn("T2A_append_cache_hit", [
    {"role": "user", "content": u1},
    {"role": "assistant", "content": a1},
    {"role": "user", "content": "Explain the memory management lifecycle in the codebase above and propose 3 improvements."},
])

u1_alt = text + "\n\n---\nQuestion: List 5 key header files in the codebase above and their primary structs."
a2b = run_turn("T2B_checkpoint_restore", [{"role": "user", "content": u1_alt}])

run_turn("T2C_code_quote_edit", [
    {"role": "user", "content": u1_alt},
    {"role": "assistant", "content": a2b},
    {"role": "user", "content": "Quote the exact header includes and top declarations from the very first file verbatim in a ```cpp block with brief inline comments."},
])
