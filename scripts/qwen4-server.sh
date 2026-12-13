#!/usr/bin/env bash
# Qwen4-35B-A3B (Unsloth UD-IQ4_XS) on 6GB+ NVIDIA GPUs via patched llama-server.
# Optimized for >128K coding-agent sessions with heavy prefix cache hits.
#
# usage: qwen4-server.sh [coding|t4|balanced|long|fast|fit] [extra llama-server args...]
#   coding   (default): 192K ctx, q4_0 KV, ub=256, auto MoE cache, DFlash2 Q4_K_M + ngram-mod (~5.7 GB VRAM on 6GB)
#   t4:                 192K ctx, q4_0 KV, ub=4096, fixed expert placement for a dedicated 16 GB Tesla T4
#   balanced:           160K ctx, q4_0 KV, ub=256, auto MoE cache, DFlash2 Q4_K_M + ngram-mod (~5.7 GB VRAM on 6GB)
#   long:               262K ctx, q4_0 KV, ub=256, auto MoE cache, DFlash2 Q4_K_M + ngram-mod (~5.7 GB VRAM on 6GB)
#   fast:                16K ctx, q8_0 KV, ub=512, auto MoE cache, DFlash2 Q4_K_M + ngram-mod (~5.2 GB VRAM on 6GB, ~40 t/s)
#   fit:                 16K ctx, q8_0 KV, shared experts on CPU, MTP-1 fallback                 (~3.0 GB VRAM)
#
# Environment overrides:
#   LLAMA_SERVER            path to llama-server binary (default: $HOME/llama.cpp/build/bin/llama-server)
#   MODEL_DIR               base model directory        (default: $HOME/models/Qwen4-35B-A3B)
#   QWEN4_THREADS           CPU threads (default: physical core count, ideal for CPU MoE GEMV)
#   QWEN4_MOE_CACHE_MIB     override auto-sized GPU MoE expert cache in MiB (0 disables)
#   QWEN4_VRAM_RESERVE_MIB  VRAM safety headroom to leave free for desktop/OS (default: 300)
#   QWEN4_PREWARM           sequentially prewarm Shard 1 if >=22 GiB RAM free (default: 0 in t4, 1 otherwise)
#   LLAMA_QWEN4_PREFETCH    1 in t4 mode to upload expert weights ahead of compute; 0 disables
#   LLAMA_QWEN4_DRAFT_VOCAB 32768 (default in patched binary; 0 disables zero-VRAM 32K draft lm_head)
# OpenAI-compatible endpoint: http://127.0.0.1:8080/v1
set -euo pipefail

MODE=${1:-coding}; shift || true
LLAMA=${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}
MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B}
MODEL=${QWEN4_MODEL:-$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}  # shard 00002 (Engram) auto-loads
DFLASH_Q4=${QWEN4_DFLASH_Q4:-$MODEL_DIR/dflash2/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf}
DFLASH_Q8=${QWEN4_DFLASH_Q8:-$MODEL_DIR/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}

# Detect physical CPU cores (hyperthreading hurts bandwidth-bound CPU MoE on most CPUs)
detect_physical_cores() {
  local cores
  cores=$(lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)
  if [[ -z "$cores" || "$cores" -lt 1 ]]; then
    cores=$(nproc 2>/dev/null || echo 6)
  fi
  echo "$cores"
}
THREADS=${QWEN4_THREADS:-$(detect_physical_cores)}

LOAD_MODE=auto
if [[ "$MODE" == t4 ]]; then
  # Load CPU experts into CUDA host buffers so uploads can overlap computation.
  LOAD_MODE=none
  QWEN4_PREWARM=${QWEN4_PREWARM:-0}
  export LLAMA_QWEN4_PREFETCH=${LLAMA_QWEN4_PREFETCH:-1}
  # Short prompts finish sooner on the CPU than transferring experts over PCIe.
  export GGML_OP_OFFLOAD_MIN_BATCH=${GGML_OP_OFFLOAD_MIN_BATCH:-192}
fi

# Background sequential page-cache prewarm for Shard 1 (~20.5 GB) so mmap avoids cold random page faults.
# Leaves Shard 2 (11.5 GB Engram/PLE table) lazy-read from NVMe.
if [[ "${QWEN4_PREWARM:-1}" != "0" && -r "$MODEL" ]]; then
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
  if (( avail_kb >= 22000000 )); then
    (ionice -c 3 dd if="$MODEL" of=/dev/null bs=4M status=none 2>/dev/null || true) &
  fi
fi

# Pick best available DFlash2 drafter (falls back cleanly to built-in MTP-1 if absent)
DFLASH_ARGS=()
DFLASH_EXTRA_MIB=0
if [[ "$MODE" != "fit" && -r "$DFLASH_Q4" ]]; then
  DFLASH_ARGS=(
    -md "$DFLASH_Q4" -ngld all
    --spec-type ngram-mod,draft-dflash2
    --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 12
    --spec-draft-n-max 3 --spec-draft-p-min 0 --spec-draft-sampling probabilistic
  )
elif [[ "$MODE" != "fit" && -r "$DFLASH_Q8" ]]; then
  DFLASH_EXTRA_MIB=190
  DFLASH_ARGS=(
    -md "$DFLASH_Q8" -ngld all
    --spec-type ngram-mod,draft-dflash2
    --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 12
    --spec-draft-n-max 3 --spec-draft-p-min 0 --spec-draft-sampling probabilistic
  )
else
  DFLASH_ARGS=(--spec-type draft-mtp --spec-draft-n-max 1)
fi

# llama-server uses the last context flag. A zero value selects Qwen4's trained window.
turing_scratch_mib() {
  local ctx=$1
  shift
  while (( $# >= 2 )); do
    case "$1" in
      -c|--ctx-size|--ctx_size)
        if [[ "$2" =~ ^[0-9]+$ ]]; then
          ctx=$(( 10#$2 ))
        fi
        ;;
    esac
    shift
  done
  (( ctx > 0 )) || ctx=1048576
  # Turing MMA expands K and V to FP16: 2 tensors x 2 heads x 256 values x 2 bytes per token.
  echo $(( (ctx + 511) / 512 ))
}

# Auto-size --moe-cache-mib from live free VRAM after accounting for model and attention buffers.
configure_cached_mode() {
  local ctx=$1 kv=$2 ubatch=$3
  local base_mib=$(( $4 + DFLASH_EXTRA_MIB ))
  shift 4
  local reserve_mib=${QWEN4_VRAM_RESERVE_MIB:-300}
  local cache_mib
  if [[ -n "${QWEN4_MOE_CACHE_MIB:-}" ]]; then
    cache_mib=$QWEN4_MOE_CACHE_MIB
  else
    local gpu_info free_mib compute_cap
    if ! gpu_info=$(nvidia-smi --query-gpu=memory.free,compute_cap --format=csv,noheader,nounits 2>/dev/null); then
      # Older drivers may only expose the free memory.
      gpu_info=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || true)
    fi
    IFS=', ' read -r free_mib compute_cap <<< "$gpu_info"
    [[ "$free_mib" =~ ^[0-9]+$ ]] || free_mib=0
    if [[ "$compute_cap" == "7.5" ]]; then
      local scratch_mib
      scratch_mib=$(turing_scratch_mib "$ctx" "$@")
      # Allow another 256 MiB for the CUDA workspace that grows during inference.
      base_mib=$(( base_mib + scratch_mib + 256 ))
    fi
    cache_mib=$(( free_mib - base_mib - reserve_mib ))
    (( cache_mib > 19500 )) && cache_mib=19500
  fi
  EXTRA=(--cpu-moe -ot "$OT_BASE" -c "$ctx" -ctk "$kv" -ctv "$kv" -ub "$ubatch" -b 512)
  if (( cache_mib >= 64 )); then
    EXTRA+=(--moe-cache-mib "$cache_mib" --moe-cache-cpu-share 0.99)
  fi
}

# Single comma-separated -ot (llama-server ignores earlier -ot flags if repeated)
OT_BASE='per_layer_token_embd=CPU,token_embd\.weight=CPU'

COMMON=(
  -m "$MODEL" --alias qwen4-35b-a3b
  -ngl all --fit off
  --load-mode "$LOAD_MODE" --lazy-mode on
  -fa on -np 1 -t "$THREADS" --poll 0
  # Cap prompt-cache RAM at 2 GiB so ~25 fine-grained GDN+DFlash2 checkpoints (~81 MiB each)
  # stay hot for coding-agent cache hits without evicting the 20.5 GB Shard 1 from page cache.
  -cram 2048 -ctxcp 32 -cms 2048
  --no-mmproj --jinja
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
  --host 127.0.0.1 --port 8080
)

# Cached modes take context length, KV type, microbatch size and base VRAM in MiB.
case "$MODE" in
  coding)   configure_cached_mode 196608 q4_0 256 4220 "$@" ;;
  t4)
    # Keep later expert layers on the GPU and batch more tokens per transfer.
    EXTRA=(--n-cpu-moe 26 -ot "$OT_BASE" -c 196608 -ctk q4_0 -ctv q4_0 -ub 4096 -b 4096)
    ;;
  balanced) configure_cached_mode 163840 q4_0 256 3960 "$@" ;;
  long)     configure_cached_mode 262144 q4_0 256 4680 "$@" ;;
  fast)     configure_cached_mode 16384  q8_0 512 2850 "$@" ;;
  fit)
    EXTRA=(--cpu-moe -ot "${OT_BASE},ffn_.*_shexp=CPU" -c 16384 -ctk q8_0 -ctv q8_0 -ub 256 -b 512)
    ;;
  *)
    echo "usage: $0 [coding|t4|balanced|long|fast|fit] [extra args]" >&2
    exit 1
    ;;
esac

exec "$LLAMA" "${COMMON[@]}" "${DFLASH_ARGS[@]}" "${EXTRA[@]}" "$@"
