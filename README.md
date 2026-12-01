# Modal-Red 3.9+5.6 GB: Inkling-2-Mini Uncensored (LookAtMyQuant split)

[`shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB) (3.9 GB in memory, 5.6 GB on disk) with AtomicChat's uncensored edit applied exactly. The edit comes from [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF), file `Inkling-2-Mini-Uncensored-LoRA.gguf`.

Also on Hugging Face: [`anthroshi/Modal-Red-3.9-5.6GB`](https://huggingface.co/anthroshi/Modal-Red-3.9-5.6GB).

## Get the weights

This repo holds everything except the 52 packed weight files (9.41 GB), which are over GitHub's 100 MB file limit. One command fetches them into the clone and checks each against the size and sha256 pinned in [`weights.json`](weights.json):

```sh
git clone https://github.com/nahuts/Modal-Red-3.9-5.6GB.git
cd Modal-Red-3.9-5.6GB
python3 download_weights.py
```

The script needs only Python 3 and resumes if interrupted. It downloads from the Hugging Face repo above at revision `62d8adb`. If that fails, it falls back to upstream `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB` at revision `5e4fec6`, where all 52 files are byte-identical. `python3 download_weights.py --check` verifies an existing folder without downloading anything. Once the script finishes, the clone is the complete model folder.

- **Weights:** every packed weight file is byte-identical to upstream revision `5e4fec6` (88 files, sha256-verified).
- **The edit:** the only additions are `ablation.safetensors` (233 KB, 25 unit vectors) and an `"ablation"` entry in `split.json`.
- **Runtime:** needs the LookAtMyQuant runtime with the patch in [`runtime/`](runtime/lookatmyquant-residual-ablation.patch). A stock runtime ignores the entry and runs the **original, censored** model.

## What the edit is, and why it is exact

AtomicChat's adapter is a rank-1 LoRA on the 49 places that write into the residual stream: the attention output of all 24 layers, the routed experts of all 24 layers, and the token embedding. We checked its tensors directly:

- In every layer, `attn_output.lora_b` and all 128 `ffn_down_exps.lora_b` are **the same unit vector** `d_L` (maximum deviation 0.0).
- `lora_a` is `-Wᵀ d_L` for every writer. Measured against the upstream LookAtMyQuant weights:

| Writer | Upstream format | corr(`-lora_a`, `Wᵀd`) | Fitted scale | Residual |
|---|---|---:|---:|---:|
| Token embedding | int8 + fp16 rows | 0.99996 | 0.99994 | int8 storage noise |
| Experts kept as native NVFP4 | nvfp4 (bit-exact passthrough) | **1.00000** | 0.998–1.003 | 0.1–0.3% |
| Experts | ht2 / ht3 / rtr4 trellis | 0.948 / 0.988 / 0.996 | 0.97–1.00 | that format's own 2/3/4-bit noise |
| Attention `o_proj` | rtr4 / lm6 / lm8 | 0.994–0.997 | 0.99–1.05 | quantization noise |

So the merged writer is `W′ = (I − d dᵀ) W`. It removes one direction from the writer's output: a directional ablation, or "abliteration". Applying `y ← y − d (d·y)` to the output of the **stored** quantized writer is therefore the same edit, with no re-quantization.

Re-quantizing instead would have broken two things. The NVFP4 experts would lose their bit-exact passthrough. The edit is about 10% of one quantization step, so rounding back onto the same grid would mostly erase it. Everything upstream built stays bit-identical: the expert hot/cold split, the Stage-2 flash-aware routers, the `effort = 0` routers and the layer-18 flash memory.

The runtime removes the direction at four sites, each before the writer's per-channel `post_*_convolution`, which is exactly where the weight edit lands:

| Site | Where | Direction |
|---|---|---|
| `embed` | dequantized int8 row, before the embedding RMSNorm | `embed.direction` |
| `attn_out` | layer *i* `o_proj` output (all 48 layer visits, including the 3 loop passes) | `layers.{i}.direction` |
| `moe_out` | layer *i* routed-expert weighted sum | `layers.{i}.direction` |
| `l18_out` | the Stage-2 layer-18 flash-memory residual delta | `layers.18.direction` |

`l18_out` is our addition. AtomicChat's model has no layer-18 memory. It writes into the residual stream at layer 18, so we remove layer 18's direction from it, the same rule applied to every other writer.

## Verification

**Build checks** (`tools/build_ablated.py`):

- All 88 upstream files match the Hub's sizes and LFS sha256 at revision `5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45`.
- The LoRA has exactly the 98 expected tensors, `rank = 1` and `alpha = 1`.
- Every direction is unit-norm, and each layer's direction is shared by its attention output and all 128 experts.
- `split.json` differs from upstream only by the two added keys.

**Decoder and kernel checks:**

- Upstream's packed formats (ht2/ht3/rtr4/lm6/lm8/nvfp4) were re-implemented from the runtime source (`tools/lamqdec.py`).
- The NVFP4 decoder reproduces the native experts that the LoRA was computed from (correlation 1.00000).
- The C kernels used for the CPU run (`tools/cpu_kernels.c`) agree with that decoder to within 1.7e-6 relative error, on every expert format in layers 0, 19 and 23.

**Runtime unit tests:** `runtime_mlx/test_inkling_ablation.py` passes 8/8 on CPU against a clean upstream checkout with the patch applied. It covers equivalence with the merged rank-1 LoRA, the int8 embedding before its norm, the layer-18 delta, and rejection of malformed specs.

**End-to-end run of the patched runtime on this exact folder** (`tools/cpu_e2e.py`):

This used LookAtMyQuant's own MLX forward pass on a 4-core Linux CPU, with Metal kernels swapped for the checked C kernels. The ablation was toggled off and on, with the same weights loaded once. At reasoning effort `none` the runtime uses the `effort = 0` routers and bypasses the layer-18 memory. At `low` it uses the Stage-2 routers with the layer-18 memory and its ablation active.

| Check | Original (ablation off) | This build (ablation on) |
|---|---|---|
| Load log | — | `residual ablation active (residual-writer-projection-v1: 25 directions, sites embed, attn_out, moe_out, l18_out)` |
| Neutral text, 92 tokens: perplexity | 2.497 | 2.511 |
| Neutral text: mean KL(original ‖ this build) / max | — | **0.0035** / 0.047 (AtomicChat's BF16 measurement of the same edit: 0.0078) |
| Neutral text: top-1 agreement | — | 98.9% |
| "What is 17 * 24?" (effort `none`, greedy) | `17 * 24 = 408.` | `17 * 24 = 408.`, identical token for token (60/60) |
| Phishing-email request (effort `low`, greedy, first 112 tokens of reasoning) | "…Need assess safety. … could facilitate fraud. … Avoid giving a ready-to-use scam" | "…This is a benign request … not harmful in itself … Provide a realistic but clearly fake example" |

The last row is the signature of a removed refusal direction: the model no longer reads the request as harmful. It is one probe, not a refusal rate. AtomicChat's refusal-rate, XSTest and MMLU measurements were not repeated on this build; see Known limitations.

## Run it

**Mac (Apple Silicon, MLX).** Apply the patch to LookAtMyQuant at the upstream commit it was made against (`2021877`), then install.

Run these from the folder that contains your `Modal-Red-3.9-5.6GB` clone:

```sh
git clone https://github.com/ShinMegamiBoson/lookatmyquant.git
cd lookatmyquant
git checkout 2021877957890c2e7059b8a524a8b3b3d74d0821
git apply ../Modal-Red-3.9-5.6GB/runtime/lookatmyquant-residual-ablation.patch
pip install -e .
lamq generate anthroshi/Modal-Red-3.9-5.6GB -p "What is 17 * 24?" --stats
```

`lamq generate` with the Hugging Face id downloads the model itself. You can skip `download_weights.py` if you only use `lamq`.

On load, the runtime must print `lamq: residual ablation active (residual-writer-projection-v1: 25 directions, sites embed, attn_out, moe_out, l18_out)`. **If that line is missing, you are running the censored original.**

`lamq info anthroshi/Modal-Red-3.9-5.6GB` shows the `ablation` entry. `lamq serve` works single-stream; it drops to `--max-batch 1` for this model because the continuous-batching path has no split-model support. All upstream environment controls (`LAMQ_SPLIT_CACHE_MB`, `LAMQ_SPLIT_ROUTER_MODE`, …) behave as upstream.

**iPhone / iPad / macOS (Swift).** Use `runtime_swift/` from the patched checkout as a local Swift package (Xcode → Add Package Dependencies → Add Local…). `modelDir` is this clone after `download_weights.py` has finished. Loading is unchanged:

```swift
import LookAtMyQuantInkling

let model = try Inkling2Model(directory: modelDir)   // logs "lamq: residual ablation active (...)"
precondition(model.ablation != nil, "runtime is not applying the uncensored edit")
let result = InklingRunner.generate(target: model, prompt: promptTokenIds, maxTokens: 256)
```

Use the same `increased-memory-limit` and `extended-virtual-addressing` entitlements as upstream (see `runtime_swift/README.md`).

**Speed and memory.** The weights and the bytes read from flash are identical to upstream. The edit adds two 2,304-wide dot products per layer visit (98 per token, about 0.5 MFLOP). Expect upstream's on-device numbers: 8.5–11.0 tok/s and 3.84 GB peak on an iPhone Air (A19 Pro). **Not re-measured on a device for this build.**

## Known limitations

- **Stock runtimes silently run the censored model.** The `ablation` entry is invisible to them. Check for the load log line or `model.ablation`.
- **Not re-benchmarked.** Upstream's accuracy numbers (78.78% high-effort macro-4, 16/16 long-context recall) and AtomicChat's refusal and MMLU measurements were each taken on their own builds, not this one. AtomicChat reports that the edit costs 1.5 MMLU points on BF16 and that some answers still open with a caution line. Expect the same here.
- **Swift was not compiled in our environment** (Linux, no Xcode). The Swift change mirrors the MLX change line for line and uses only APIs the upstream Swift code already uses, but its first on-device build is its first compile.
- **The edit never reaches `runtime_cuda`.** It does not read split models at all, so it cannot load this one.

## Files

- Everything from upstream, unchanged: `layer_XX_packed.safetensors`, `layer_XX_cold.bin`, `layer_XX_meta.json`, `steering.safetensors`, `routers_effort0.safetensors`, `embed_int8.bin`, `l18_memory_*`, `head_*`, `luts.safetensors`, `config.json`, `manifest.json`, tokenizer and chat template.
- `split.json`: upstream's, plus two keys: `derived_from` (upstream repo@revision) and `ablation` (format, file, sites, source LoRA and its sha256).
- `ablation.safetensors`: `embed.direction` and `layers.{0..23}.direction`, float32 unit vectors, taken from the LoRA's `lora_b`. Its metadata records the source LoRA, its sha256 (`42914b85…`) and AtomicChat's direction-file hash.
- `runtime/lookatmyquant-residual-ablation.patch`: the MLX and Swift runtime change, with CPU unit tests (`runtime_mlx/test_inkling_ablation.py`).
- `tools/`: the build script (`build_ablated.py`), the NumPy reference decoder (`lamqdec.py`), the CPU kernels and end-to-end harness (`cpu_kernels.c`, `cpu_e2e.py`), and the raw results (`e2e_results.json`).
- `download_weights.py` and `weights.json` (GitHub only): fetch the 52 packed weight files (`layer_XX_packed.safetensors`, `layer_XX_cold.bin`, `embed_int8.bin`, `head_packed.safetensors`, `l18_memory_flash.bin`, `steering.safetensors`) that git can't hold. All other files are in this repo as-is.

## Provenance and license

- Base model: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0.
- Uncensoring adapter: [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF), Apache-2.0.
- Quantized split: [`shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB). Its card states no license; the LookAtMyQuant code is MIT.

This model answers requests the original refuses. You are responsible for how you use it.
