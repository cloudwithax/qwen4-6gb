# qwen4-6gb

Run **Qwen4-35B-A3B** (56B total incl. Engram/PLE, 35B active MoE trunk, 3B active/token) with **up to 262K context**, **~122 t/s flat long-context prefill**, **~28–64 t/s speculative decode**, and **on-demand cold-start + idle auto-stop** on a **6 GB NVIDIA GTX 1060** (Pascal `sm_61`) — and even faster on newer 6 GB / 8 GB / 12 GB / 16 GB+ NVIDIA GPUs.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (`6606b17`) with a surgical patchset adapting non-Blackwell ideas from [qwengine](https://github.com/satellitedown/qwengine) alongside Pascal/CUDA long-context fixes, DFlash2 `Q4_K_M` + `ngram-mod` speculation, dynamic VRAM-aware MoE caching, and `systemd --user` socket activation.

---

## Benchmarks (GTX 1060 6GB + Ryzen 5 5500 + 32 GB RAM + NVMe)

| Mode / Workload | Context | Prefill | Decode (`temp=0.7`) | Peak VRAM (used / free) |
| --- | --- | --- | --- | --- |
| Unpatched baseline (`balanced`, MTP-1) | 16K | ~56 t/s (`pp66`) | 25.5 t/s | ~3.8 GiB |
| Unpatched `long` (MTP-1, `output.weight` on CPU) | 262K | ~56 t/s @ 100K | ~17–20 t/s | ~5.0 GiB |
| **`fast`** (`q8_0` KV, auto MoE cache, DFlash2 `Q4_K_M` + `ngram-mod`) | 16K | **~185 t/s** (`pp512`) | **40.36 t/s** | 5,208 / 856 MiB |
| **`long`** (`q4_0` KV, native `Q4_0` FA, ~850 MiB auto MoE cache) | 262K | **~122–130 t/s** | **35.14 / 38.21 t/s** (short) | 5,624 / 440 MiB |
| **`coding` 192K — Turn 1 cold 135K codebase** | 135,072 tok | **122.5 t/s** (flat 0.5K→135K) | 15.4 t/s *(pre-`q4_0` FA)* | 5,763 / 301 MiB |
| **`coding` 192K — Turn 2A append cache hit** | 135,327 cached + 499 new | **4.20s (118.9 t/s)** | 16.2 t/s *(pre-`q4_0` FA)* | 5,763 / 301 MiB |
| **`coding` 192K — Turn 2B checkpoint restore** | 134,812 cached + 238 new | **2.29s (103.7 t/s)** | 19.3 t/s *(pre-`q4_0` FA)* | 5,763 / 301 MiB |
| **`coding` 192K — Turn 2C code quoting/edit** | 135,305 cached + 48 new | **1.09s** | **25.77 t/s** *(pre-`q4_0` FA / `n_max=3`)* | 5,763 / 301 MiB |
| **`coding` 192K — 36K multi-turn (native `Q4_0` FA + `n_max=12`)** | 36K active | **120.8 t/s** / **0.39s** hit / **2.29s** ckpt | **28.0–30.6 t/s** (**64.27 t/s** code edit!) | 5,759 / 305 MiB |

- **Needle recall**: Verified at **45.4% depth in 135K tokens** (`VERMILION-4471-OTTER` recalled accurately) and at **25% depth in 24K tokens** with verbatim surrounding C++ recall (`28.22 t/s` greedy).
- **Zero-VRAM idle + cold start**: With `systemd` socket activation, idle usage is **0 MiB VRAM / 0 RAM**; a cold request from `pi` boots the backend and responds in ~6s, then auto-stops after 15 minutes idle.

> **Newer / larger NVIDIA GPUs (RTX 20xx / 30xx / 40xx / 50xx, 8 GB – 24 GB+)**:
> Every model-side optimization (DFlash2 tap fix, zero-VRAM 32K draft head, DFlash2 compute-buffer cap, sparse `Q4_0` row-dequantization, `ngram-mod` + DFlash2 chaining, checkpoint tuning) applies on all CUDA GPUs. `scripts/qwen4-server.sh` automatically detects your physical CPU cores and sizes `--moe-cache-mib` from live `nvidia-smi` free VRAM (up to 19.5 GiB), so cards with 8–24 GB automatically cache far more hot MoE experts on GPU.

---

## What's Inside the Patch

[`patches/llama.cpp-6606b17-qwen4-dflash2-pascal.patch`](patches/llama.cpp-6606b17-qwen4-dflash2-pascal.patch) (13 files against `ggml-org/llama.cpp@6606b17`):

1. **DFlash2 Target Tap Fix (`src/models/qwen4exp.cpp`)** — Taps normalized gated `attn_mix.cur` instead of unnormalized `hc_stream_mean(res_hc)`, matching DFlash2 training (`qwengine` / RadixArk). Boosts DFlash2 acceptance **+40–60%**.
2. **Zero-VRAM 32K Draft Head + Compact `top_k` (`src/models/qwen4exp.cpp`, `src/models/dflash.cpp`, `src/models/dflash2.cpp`)** — Adapted from `qwengine`: uses two zero-copy `ggml_view_2d` slices of `output.weight` (`0..32767` top BPE frequency ranks + `248044..248076` all 33 Qwen4 control specials), cutting draft `lm_head` bandwidth **7.6×** (`0 MiB` extra VRAM) and remapping special indices back before selector lookup. Target verification still uses the full 248,320 vocabulary (exact outputs). Controlled by `LLAMA_QWEN4_DRAFT_VOCAB` (default `32768`, `0` disables).
3. **DFlash2 Compute Buffer Cap (`src/llama-context.cpp`)** — Caps `LLM_ARCH_DFLASH` `n_tokens_res` to `min(n_tokens, max(dflash_block_size * n_seqs, 32))`, cutting DFlash2 CUDA compute VRAM from **511.5 MiB → 9.65 MiB** (`-502 MiB` saved).
4. **Sparse FlashAttention Tile Kernel + Native `Q4_0` Tile Load on Pre-Turing NVIDIA (`ggml/src/ggml-cuda/fattn.cu`, `fattn-tile.cu`, `fattn-tile.cuh`, `fattn-common.cuh`, `fattn-tile-instance-f16-f16-dkq256-dv256.cu`)** — Removes the `#ifdef GGML_USE_HIP` / `GCN` gate on sparse `fattn-tile` (**>2× faster prefill past 100K**) and adds direct `block_q4_0 -> float` tile loading for `DKQ=256, DV=256`, eliminating the **328 MiB** (192K) / **468 MiB** (262K) F16 KV scratch buffer and handing that VRAM directly to `--moe-cache-mib`.
5. **Row-Selective `Q4_0 -> F16` Sparse KV Dequantization (`ggml/src/ggml-cuda/convert.cu`, `fattn-common.cuh`)** — Adds `dequantize_block_q4_0_f16_rows` and runs sparse mask compaction before KV dequantization for GPUs using the F16 MMA path (**16×–32× less KV dequantization bandwidth at 135K–262K**).
6. **Zero-Checkpoint `rs_replay` for Long `ngram-mod` Drafts (`common/common.h`)** — Extends `need_n_rs_seq()` to cover explicit `--spec-ngram-mod-n-max <= 16` drafts paired with a drafter, unlocking 12-token `ngram-mod` code-edit drafts (**64.3 t/s** at 36K context!) without 70 MiB GDN checkpoint copies.
7. **Pascal MMVQ / MMVF Micro-Fixes (`ggml/src/ggml-cuda/mmvq.cu`, `mmvf.cu`)** — Fixes integer truncation in `should_use_small_k` (`Q6_K`), enables 2-warp `small_k` on Pascal for `ncols_dst = 2..4` (`+5–9%` on `pp2`/`pp4`), and keeps tiny `<= 16`-row F32 matvecs (e.g. Qwen4's `1x2048` shared-expert gate) on `mmvf` instead of cuBLAS.

### Runtime & Server Recipe

- **DFlash2 `Q4_K_M` (`219 MiB`)**: Requantized from `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` `Q8_0` (`401 MiB`), saving **182 MiB VRAM** for MoE cache while staying equally fast/accurate.
- **Chained `--spec-type ngram-mod,draft-dflash2`**: O(1) hash lookup (`n-match 16, n-min 3, n-max 12`, covered by `rs_replay` with zero GDN checkpoint overhead) accelerates verbatim code/diff quoting up to **64+ t/s**, falling through to DFlash2 (`probabilistic`, `p-min 0`, `n-max 3`) everywhere else.
- **Dynamic VRAM-Aware MoE Cache**: `qwen4-server.sh` queries live `nvidia-smi` free VRAM at startup and sets `--moe-cache-mib` + `--moe-cache-cpu-share 0.99` (preventing PCIe upload thrash) + `--poll 0` while reserving 300 MiB for the desktop/compositor.
- **Coding-Agent Cache & Page-Cache Balance**: `-cram 2048 -ctxcp 32 -cms 2048` keeps ~25 fine-grained GDN + DFlash2 checkpoints (~81 MiB each) hot in RAM without evicting the 20.5 GB Shard 1 from Linux page cache; Shard 2 (11.5 GB Engram/PLE) stays lazy-read from NVMe (`--lazy-mode on`). Optional background sequential prewarm (`QWEN4_PREWARM=1`) avoids cold random page faults when `>=22 GiB` RAM is available.

---

## Requirements

- Linux with NVIDIA GPU (**>= 6 GB VRAM**, Pascal `sm_61` or newer) + CUDA Toolkit + CMake + C++ compiler
- **32 GB system RAM** recommended (Shard 1 is 20.5 GB; works with less via mmap + NVMe, slower on misses)
- **~35 GB free disk** (fast NVMe recommended for lazy Engram/PLE reads)
- `huggingface_hub` (`pip install -U huggingface_hub`), `curl`, `jq` (for benchmarks)

---

## Quickstart

```bash
git clone https://github.com/cloudwithax/qwen4-6gb.git
cd qwen4-6gb

# 1. Clone llama.cpp @ 6606b17, apply patch, build CUDA binaries, download GGUFs, quantize DFlash2 Q4_K_M
./scripts/setup.sh

# 2. Run the server directly (default: 192K coding-agent mode on http://127.0.0.1:8080/v1)
./scripts/qwen4-server.sh
```

### NVIDIA Tesla T4 (Turing, SM 7.5)

On a single T4, setup detects compute capability 7.5 and builds the Q4_0, Q8_0 and FP16 FlashAttention kernels used by the presets. To target the T4 when building without a visible GPU, run `CUDA_ARCH=75 ./scripts/setup.sh`. The tested toolchain uses CUDA 12.8 with cuBLAS and NVML development headers and CMake 3.31.

Turing's tensor cores use FP16 scratch space for quantized keys and values. The launcher allows 2 KiB per context token (384 MiB in `coding`, 512 MiB in `long`) plus 256 MiB for CUDA workspace when sizing the MoE cache. An explicit `QWEN4_MOE_CACHE_MIB` overrides automatic sizing.

For a dedicated 16 GB T4, run `./scripts/qwen4-server.sh t4`. This preset keeps the first 26 layers' expert weights in host memory and the remaining expert weights on the GPU. It processes up to 4,096 tokens per microbatch to spread transfer costs across more tokens. It uses fixed placement, so the MoE cache and VRAM reserve environment variables apply only to the cached presets. Use `coding` when sharing VRAM.

Rerun `SKIP_MODELS=1 ./scripts/setup.sh` after upgrading an existing build. The [prefetch patch](patches/llama.cpp-6606b17-qwen4-prefetch.patch) lets the T4 upload the next layer's experts on a second CUDA stream while computing the current layer. It stages whole projections for microbatches of at least 1,536 tokens. Smaller batches run faster with selective expert transfers on the tested T4. Set `LLAMA_QWEN4_PREFETCH=0` to disable prefetch.

The `t4` preset uses `--load-mode none` to load host weights into CUDA host buffers, skips the background page-cache prewarm, and keeps the Engram table lazy. This trades additional startup time and resident RAM for faster uploads. For small batches, `GGML_OP_OFFLOAD_MIN_BATCH=192` keeps expert work on the CPU for the host layers.

### Modes

```bash
./scripts/qwen4-server.sh coding     # (default) 192K ctx, q4_0 KV, ub=256, auto MoE cache
./scripts/qwen4-server.sh t4         # 192K ctx, q4_0 KV, ub=4096, dedicated Tesla T4
./scripts/qwen4-server.sh balanced   # 160K ctx, q4_0 KV, ub=256, larger auto MoE cache
./scripts/qwen4-server.sh long       # 262K ctx, q4_0 KV, ub=256, full context
./scripts/qwen4-server.sh fast       # 16K ctx,  q8_0 KV, ub=512, max speed (~40 t/s on GTX 1060)
./scripts/qwen4-server.sh fit        # 16K ctx,  ~3.0 GB VRAM low-VRAM fallback (MTP-1)
```

Environment knobs: `LLAMA_SERVER`, `MODEL_DIR`, `QWEN4_THREADS`, `QWEN4_MOE_CACHE_MIB`, `QWEN4_VRAM_RESERVE_MIB`, `QWEN4_PREWARM`, `LLAMA_QWEN4_DRAFT_VOCAB`.

---

## On-Demand Cold Start + Idle Auto-Stop (`systemd --user`)

Keep `http://127.0.0.1:8080/v1` always available with **0 MiB VRAM when idle**, seamless ~2–6s cold start on first request, and automatic VRAM release after 15 minutes with no active connections:

```bash
./systemd/install-systemd.sh              # defaults: mode=coding, idle_timeout=15m
# or customize:
./systemd/install-systemd.sh long 20m
```

Useful commands:
```bash
systemctl --user status qwen4-proxy.socket qwen4-server.service
journalctl --user -u qwen4-server.service -f
systemctl --user stop qwen4-proxy.service   # free VRAM immediately; socket stays armed
```

---

## Connecting Coding Agents (`pi` / OpenAI-Compatible Clients)

Point any OpenAI-compatible client at `http://127.0.0.1:8080/v1` with model ID `qwen4-35b-a3b` (any non-empty API key, e.g. `local`).

For **[pi](https://github.com/badlogic/pi-mono)**, merge [`configs/pi-provider.json`](configs/pi-provider.json) into `~/.pi/agent/models.json` and set in `~/.pi/agent/settings.json`:
```json
{
  "defaultProvider": "qwen4-local",
  "defaultModel": "qwen4-35b-a3b"
}
```

---

## Benchmarking

```bash
# Short-context coding speed
./scripts/bench.sh 8080 3

# Long-context NIAH + multi-turn cache-hit + checkpoint-restore + code-quote benchmark
./scripts/bench-fullctx.py --port 8080 --tokens 135000
```

---

## Credits

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — Qwen4, DFlash2, MoE cache, and CUDA backends
- [satellitedown/qwengine](https://github.com/satellitedown/qwengine) — inspiration for the zero-VRAM reduced draft vocabulary head, DFlash2 layer-input tap alignment, and page-cache prewarm strategy
- [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — `UD-IQ4_XS` dynamic quant
- [RadixArk](https://huggingface.co/RadixArk) & [foobarbif](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) — Qwen4-35B-A3B DFlash2 drafter
