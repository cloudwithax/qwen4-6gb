#!/usr/bin/env bash
# End-to-end builder & model downloader for Qwen4-35B-A3B on 6GB+ NVIDIA GPUs.
# Clones llama.cpp at the tested commit, applies the Qwen4/DFlash2/Pascal patch,
# compiles for your native CUDA architecture, downloads the GGUFs, and quantizes DFlash2 to Q4_K_M.
#
# Environment overrides:
#   LLAMA_DIR   (default: $HOME/llama.cpp)
#   MODEL_DIR   (default: $HOME/models/Qwen4-35B-A3B)
#   CUDA_ARCH   (auto: 75 on a T4, native otherwise; e.g. 61 for GTX 1060, 86 for RTX 30xx)
#   SKIP_BUILD  (default: 0)
#   SKIP_MODELS (default: 0)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCHES=(
  "$REPO_ROOT/patches/llama.cpp-6606b17-qwen4-dflash2-pascal.patch"
  "$REPO_ROOT/patches/llama.cpp-6606b17-qwen4-prefetch.patch"
)
LLAMA_COMMIT="6606b17"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B}"
JOBS="$(nproc 2>/dev/null || echo 4)"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  # NVIDIA's Ubuntu packages can install nvcc outside PATH.
  if [[ -z "${CUDACXX:-}" && -x /usr/local/cuda/bin/nvcc ]] && ! command -v nvcc >/dev/null; then
    export CUDACXX=/usr/local/cuda/bin/nvcc
  fi

  if [[ -z "${CUDA_ARCH:-}" ]]; then
    CUDA_ARCH=native
    if [[ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)" == "7.5" ]]; then
      CUDA_ARCH=75
    fi
  fi

  # On Turing, build only the KV combinations used by the server presets and drafter.
  FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16"
  if [[ "$CUDA_ARCH" != 75 && "$CUDA_ARCH" != 75-real ]]; then
    FA_QUANTS+=";bf16-bf16;f8_e4m3-f8_e4m3"
  fi

  echo "==> Preparing llama.cpp at commit $LLAMA_COMMIT in $LLAMA_DIR"
  if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  else
    git -C "$LLAMA_DIR" fetch origin
  fi

  git -C "$LLAMA_DIR" checkout "$LLAMA_COMMIT"

  for patch_file in "${PATCHES[@]}"; do
    if git -C "$LLAMA_DIR" apply --check "$patch_file" 2>/dev/null; then
      echo "==> Applying patch: $(basename "$patch_file")"
      git -C "$LLAMA_DIR" apply "$patch_file"
    elif git -C "$LLAMA_DIR" apply --reverse --check "$patch_file" 2>/dev/null; then
      echo "==> Patch already applied: $(basename "$patch_file")"
    # The first prefetch build used a 512-token cutoff. Only undo a complete match.
    elif [[ "$patch_file" == *-qwen4-prefetch.patch ]] &&
         sed 's/ne\[2\] >= 1536/ne[2] >= 512/' "$patch_file" | git -C "$LLAMA_DIR" apply --reverse - 2>/dev/null; then
      echo "==> Updating the prefetch cutoff to 1536 tokens"
      git -C "$LLAMA_DIR" apply "$patch_file"
    else
      echo "ERROR: Cannot apply $patch_file to $LLAMA_DIR at $LLAMA_COMMIT" >&2
      exit 1
    fi
  done

  echo "==> Building llama-server, llama-quantize, llama-bench (CMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH)"
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DGGML_CUDA_FA_QUANTS="$FA_QUANTS"
  cmake --build "$LLAMA_DIR/build" --target llama-server llama-quantize llama-bench -j "$JOBS"
fi

if [[ "${SKIP_MODELS:-0}" != "1" ]]; then
  if command -v hf >/dev/null 2>&1; then
    HF_CMD=(hf download)
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CMD=(huggingface-cli download)
  else
    echo "ERROR: Neither 'hf' nor 'huggingface-cli' found. Install via: pip install -U huggingface_hub" >&2
    exit 1
  fi

  echo "==> Downloading Qwen4-35B-A3B UD-IQ4_XS (~31 GB across 2 shards) into $MODEL_DIR"
  mkdir -p "$MODEL_DIR/dflash2"
  "${HF_CMD[@]}" unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-*.gguf" \
    --local-dir "$MODEL_DIR"

  echo "==> Downloading DFlash2 Q8_0 drafter (~411 MiB)"
  "${HF_CMD[@]}" foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
    dflash2-Qwen4-35B-A3B-Q8_0.gguf \
    --local-dir "$MODEL_DIR/dflash2"

  DFLASH_Q8="$MODEL_DIR/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
  DFLASH_Q4="$MODEL_DIR/dflash2/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf"
  if [[ ! -f "$DFLASH_Q4" ]]; then
    echo "==> Quantizing DFlash2 Q8_0 -> Q4_K_M (401 MiB -> 219 MiB, saves 182 MiB VRAM)"
    "$LLAMA_DIR/build/bin/llama-quantize" --allow-requantize "$DFLASH_Q8" "$DFLASH_Q4" Q4_K_M "$JOBS"
  fi
fi

echo ""
echo "Done! Start the server with:"
echo "  $REPO_ROOT/scripts/qwen4-server.sh"
echo ""
echo "Or install the on-demand cold-start + idle auto-stop systemd service with:"
echo "  $REPO_ROOT/systemd/install-systemd.sh"
