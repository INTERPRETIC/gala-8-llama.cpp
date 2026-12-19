# gala-8-llama.cpp

llama.cpp patch that runs [GALA-8-GGUF](https://huggingface.co/InterpreticAI/GALA-8-GGUF), INTERPRETIC AI's long-context edition of Inkling 2 Mini, on 12 GB and 16 GB GPUs.

GALA-8 stores the full-attention KV cache as a compressed latent: 2.25 KiB per token instead of 18 KiB. Upstream llama.cpp already supports Inkling 2 Mini, but not this KV layout, so stock llama.cpp, LM Studio and Ollama cannot load GALA-8. This patch adds it.

## Requirements

| | |
|---|---|
| llama.cpp base | [`ggml-org/llama.cpp@53e4a1a`](https://github.com/ggml-org/llama.cpp/commit/53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee) |
| Weights | [InterpreticAI/GALA-8-GGUF](https://huggingface.co/InterpreticAI/GALA-8-GGUF) |
| Tested GPU | NVIDIA RTX 3090 (24 GB, SM86), CUDA 12.8 |

## Build

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee
curl -LO https://raw.githubusercontent.com/INTERPRETIC/gala-8-llama.cpp/main/gala8-llama.cpp.patch
git apply gala8-llama.cpp.patch
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build -j --target llama-server llama-cli llama-bench
```

## Run

```bash
hf download InterpreticAI/GALA-8-GGUF --local-dir ~/models/GALA-8-GGUF

./build/bin/llama-server \
  -m ~/models/GALA-8-GGUF/GALA-8-Q2_K-IQ4NL.gguf \
  --mmproj ~/models/GALA-8-GGUF/mmproj-GALA-8-F16.gguf \
  -c 131072 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --jinja \
  --host 0.0.0.0 --port 8080
```

`--mmproj` is only needed for image input. The server speaks the OpenAI-compatible API on port 8080.

### KV cache modes

| Mode | How to enable | What it does |
|---|---|---|
| Default | nothing | Projects through the compressed latent, then uses llama.cpp's fused FlashAttention on a regular KV cache. Fastest decoding. |
| Native latent KV | `LLAMA_INKLING2_NATIVE_MLA_KV=1` | Stores only the compressed latent in the KV cache (no V buffer for the full-attention layers). Smallest KV memory; use it for the longest contexts or for an F16 KV cache on a 16 GB GPU. |

## What the patch changes

| Area | Files |
|---|---|
| GGUF conversion and metadata (`kv_bottleneck_dims`, compressed-attention tensors) | `conversion/inkling2.py`, `gguf-py/gguf/constants.py`, `gguf-py/gguf/gguf_writer.py` |
| Model loading and graph for the compressed KV layout | `src/llama-arch.{h,cpp}`, `src/llama-hparams.h`, `src/llama-model.h`, `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/llama-graph.cpp` |
| KV cache with latent-only storage | `src/llama-kv-cache.cpp` |
| Keeps the compressed-attention tensors at full precision when quantizing | `src/llama-quant.cpp` |
| Fixes tensor-name handling for split copies in `llama-imatrix` | `tools/imatrix/imatrix.cpp` |

## License

MIT, the same as llama.cpp. See [LICENSE](LICENSE).

INTERPRETIC AI · [interpretic.ai](https://interpretic.ai)
