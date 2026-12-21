# GALA-8 for llama.cpp

Run [GALA-8-GGUF](https://huggingface.co/InterpreticAI/GALA-8-GGUF) on a single NVIDIA GPU or an AMD Ryzen AI Max (Strix Halo) system. Choose **one** patch for a clean checkout of [llama.cpp at `53e4a1a`](https://github.com/ggml-org/llama.cpp/commit/53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee). The patches are alternatives, not a series. Do not apply the original patch first.

| GPU | Patch | `GPU` below | CMake CUDA architecture |
|---|---|---|---|
| RTX 3090 (24 GB) | [RTX 3090](patches/rtx3090.patch) | `3090` | `86` |
| RTX 5090 (32 GB) | [RTX 5090](patches/rtx5090.patch) | `5090` | `120a` |

Both builds use the same GGUF files. Start with `GALA-8-Q2_K-IQ4NL.gguf` or `GALA-8-IQ2_S-MX4.gguf`. No weight conversion is required. The [original patch](gala8-llama.cpp.patch) and [its instructions](https://github.com/INTERPRETIC/gala-8-llama.cpp/blob/90022b42aef58c435ec7b4b00512b67d5f161dd4/README.md) remain available for existing installations.

## Build for your GPU

Use Linux, Bash, Git, curl, a C++ compiler, CMake, Ninja and the CUDA Toolkit. Both builds were tested with CUDA 13.2. For the RTX 5090, use a toolkit and CMake version that recognize `120a`. Check `nvcc --version` before building.

Set `GPU` on the first line. Run the commands in a new directory, using the same shell throughout.

```bash
GPU=3090  # Change to 5090 for the RTX 5090
set -e
case "$GPU" in
  3090) ARCH=86 ;;
  5090) ARCH=120a ;;
  *) printf 'Choose 3090 or 5090.\n' >&2; exit 1 ;;
esac

BASE=53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee
mkdir llama.cpp
cd llama.cpp
git init -q
git fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$BASE"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$BASE"
PATCH="rtx${GPU}.patch"
curl -fsSL "https://raw.githubusercontent.com/INTERPRETIC/gala-8-llama.cpp/main/patches/$PATCH" -o "$PATCH"
git apply --check "$PATCH"
git apply "$PATCH"

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DGGML_CUDA_FA_QUANTS=all \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DGGML_NATIVE=OFF
cmake --build build -j 4 --target llama-server llama-cli llama-bench
```

## Run a local server

If you already have the GGUF, skip the download and set `-m` to its path. Otherwise use the Hugging Face CLI to download just one file. Run from the patched `llama.cpp` directory.

```bash
hf download InterpreticAI/GALA-8-GGUF GALA-8-Q2_K-IQ4NL.gguf --local-dir models

GALA_SPARSE_PREFILL=1 ./build/bin/llama-server \
  -m models/GALA-8-Q2_K-IQ4NL.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  -c 131072 -b 4096 -ub 4096 -np 1 --cache-ram 0 \
  --host 127.0.0.1 --port 8080
```

Open [the local interface](http://127.0.0.1:8080/) or check readiness from a second terminal with `curl -fsS http://127.0.0.1:8080/health`. The OpenAI-compatible API is at `http://127.0.0.1:8080/v1`.

### Long contexts and accuracy

- Start at `-c 131072`. For a single sequence with sufficient free VRAM, try `-c 1048576`. The limit includes both input and generated tokens. A full window leaves little spare VRAM on the RTX 3090. Reduce `-c` if allocation fails.
- **Sparse prefill** is enabled by default in both GPU patches. It is an approximation for long inputs. Later tokens in the same input chunk can affect earlier positions, so results can depend on chunk boundaries. Do not assume identical prefix states when reusing a cache.
- **Dense prefill:** change `GALA_SPARSE_PREFILL=1` to `GALA_SPARSE_PREFILL=0` and restart the server for prefix-sensitive workloads or perplexity evaluation. This bypasses sparse selection without disabling compressed KV storage. Long inputs take longer to process.
- On the RTX 5090, add `GALA_NVFP4=0` before the executable to disable NVFP4 acceleration independently of the prefill setting. On the RTX 3090, the corresponding INT4 acceleration switch is `GGML_CUDA_INT4_TC=0`.

## AMD Ryzen AI Max (Strix Halo)

The RTX 3090 patch also builds with ROCm for `gfx1151`. Use ROCm instead of the CUDA Toolkit. Run the build steps above with `GPU=3090`, but replace the two `cmake` commands with:

```bash
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DGGML_NATIVE=OFF
cmake --build build -j 8 --target llama-server llama-cli llama-bench
```

Run the server with the same command as above. `GALA-8-Q8_0.gguf` fits comfortably in unified memory and is the recommended file on this platform.

To switch GPUs or return to the original patch, start with a separate clean checkout at the pinned revision and build again. Do not reuse a build directory from another patch.

## License

MIT, the same as llama.cpp. See [LICENSE](LICENSE).

INTERPRETIC AI · [interpretic.ai](https://interpretic.ai)