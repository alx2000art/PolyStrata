# Muse-Glimmer 1.5 30B (`strata-poly`)

`strata-poly` also runs Muse-Glimmer 1.5 30B: llama.cpp's architecture `muse-glimmer`, read from the GGUF files
of [mradermacher](https://huggingface.co/mradermacher/Muse-Glimmer-1.5-30B-heretic-v2-GGUF) (quants of
`meepen/Muse-Glimmer-1.5-30B-heretic-v2`, an abliterated fine-tune of `meta-models/Muse-Glimmer-1.5-30B`).
The server, the web app and the API are the ones the README describes.

It is new here, and it has not been run on a card yet: the code is checked against llama.cpp's graph
(`src/models/muse-glimmer.cpp`) and the quants' headers, not against answers.

## The model

- **Dense**: 52 layers, hidden size 6656, SwiGLU FFN 19,968 wide; no routed experts.
- **Attention**: GQA, 32 query heads and 2 key/value heads of 128 values, RMS norm on queries and keys (the file's
  `attn_q_norm` carries the `qk_scale_factor`).  The sliding-window layers rotate queries and keys by the position
  (RoPE theta 500,000 on all 128 values in the consecutive-pair NORM layout); the full-attention layers do **not**
  rotate them (llama.cpp: `rope_pattern = is_swa_impl`, so `has_rope()` is false on the full layers and
  `build_rope()` returns the normed tensor unchanged; the model's config says the same with `layer_rope_theta = 0`
  for the full layers).  The attention output passes the gate `sigmoid(attn_gate . attn_in)` before the output
  projection.
- **Norms**: pre-attention and pre-FFN RMS norms (eps 1e-5) and post-attention and post-FFN RMS norms (eps 1e-8)
  before the residual sums; the token embeddings are RMS-normed without weights before the first layer.
- **Sliding window**: three layers in four attend a window of 2,048 tokens and keep their caches in a ring; every
  fourth layer attends every token so far.  Context up to 1,048,576 positions.
- **Output**: vocabulary 202,048; the logits are multiplied by `logit_scale` (0.1961) and capped by tanh
  (`final_logit_softcapping` 20).
- The base model also has a vision encoder (ViT-G/14, 50 layers); `strata-poly` reads pictures through
  `strata-vision` (llama.cpp's `mtmd` library) and the model's `mmproj` file.  See [Vision](#vision).

## Which file fits a 16 GB card

A dense model has no experts to keep in RAM or stream: everything but the token table (which stays in the mapped
file) is uploaded to VRAM at load.  The table is the **dense arena**: the VRAM the weights take, before the
scratch and the attention caches (about 0.8 GiB together at the default 1024-token prompt batch and an 8K
context, less with `--prompt-batch`) and the CUDA context.

| Quant | File | Dense arena (VRAM) | On a 16 GB card |
| --- | ---: | ---: | --- |
| Q3_K_S | 11.64 GiB | 11.10 GiB | fits |
| **Q3_K_M** | 12.73 GiB | 12.19 GiB | **fits with room** (recommended) |
| Q3_K_L | 13.66 GiB | 13.12 GiB | fits at 8K to 32K with `--prompt-batch 256` |
| IQ4_XS | 14.28 GiB | 13.61 GiB | tight; try only on a headless card |
| Q4_K_S | 15.01 GiB | 14.31 GiB | does not fit |
| Q4_K_M | 15.76 GiB | 15.06 GiB | does not fit |
| Q5_K_M | 18.44 GiB | 17.58 GiB | needs more VRAM |
| Q6_K | 21.28 GiB | 20.26 GiB | needs more VRAM |

The file sizes and arena bytes come from the quants' GGUF headers.  The overhead is arithmetic, not a measurement:
on an RTX 4080 SUPER (16 GB) start with **Q3_K_M**, or Q3_K_L with `--prompt-batch 256`; a Q4_K_M file needs
llama.cpp, which can keep part of a dense model in RAM.

## Running it

Build the engine and write the tokenizer out of the GGUF, as for the other `strata-poly` models
([GLM.md](GLM.md#running-it)):

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON
cmake --build build --target strata-poly
python tools/strata_tokenizer.py --gguf Muse-Glimmer-1.5-30B-heretic-v2.Q3_K_M.gguf --out muse-tokenizer
```

One prompt without the server:

```
build/strata-poly --model Muse-Glimmer-1.5-30B-heretic-v2.Q3_K_M.gguf --max-context 32768 --tokens 200000,1234
```

With the server, a run config `muse.json`:

```json
{
  "exe": "build/strata-poly",
  "cwd": "/path/to/PolyStrata",
  "args": ["--model", "/models/Muse-Glimmer-1.5-30B-heretic-v2.Q3_K_M.gguf",
           "--max-context", "32768",
           "--prompt-batch", "512"],
  "tokenizer": "muse-tokenizer/tokenizer",
  "model_name": "muse-glimmer-1.5-30b",
  "log": "muse-engine.log"
}
```

and `python serve/server.py --engine strata --config muse.json --port 8095`.

The server reads the model's own reply format: the prompt ends on `<|start|>assistant` and the model writes
` to=self<|message|>` reasoning `<|eom|>` then `<|start|>assistant to=user<|message|>` answer `<|eot|>`.  The
`to=self` message is `reasoning_content`, `to=user` / `to=commentary` is `content`, and `<|eot|>` ends the turn
(the server's stop token).  The thinking budget's wrap-up closes the `to=self` message with
`<|eom|><|start|>assistant to=user<|message|>`.

### Tool calls

The model's own chat template (`chat_template.jinja` in the tokenizer directory, written from the GGUF's
`tokenizer.chat_template` by `tools/strata_tokenizer.py`) renders the tools, their results and the atem call
history.  A tool call is a message addressed to the tool: `to=<function name><|message|>` followed by an
`<atem:function_calls>` block of one `<atem:invoke name="...">` with `<atem:parameter name="...">value</atem:parameter>`
children per call, ended by `<|eom|>` (or `<|eot|>` when it ends the turn).  Several calls are consecutive assistant
messages, one call each.  The server parses them into the API's `tool_calls` / `tool_use` (streaming `tool_start` and
argument deltas included), runs MCP tools, and feeds the `<tool result>` history back through the template.
Parameter values follow the model's `tokenizer_config.json` response_template: JSON when they parse (numbers,
booleans, objects, arrays), otherwise the text as written, with spaces and newlines kept (`strip: false`); a
parameter declared `string` by the tool schema is always kept as its exact text.  `tool_choice` naming a tool opens
`to=<name><|message|><atem:function_calls>` with its invoke for Muse (skipping thinking); `required` with several tools
opens `to=tool` and the invoke's name.

If a tokenizer directory made before the template extraction lacks `chat_template.jinja`, re-run
`python tools/strata_tokenizer.py --gguf Muse-Glimmer-1.5-30B-heretic-v2.Q3_K_M.gguf --out muse-tokenizer` (the
template is embedded in the GGUF, it does not need a separate download).  The official model card is
<https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B> and the same template is in
<https://github.com/meta-models/muse-inference/blob/main/tokenizers/glimmer_1_5/chat_template.jinja>.

### DFlash-2 drafting

Meta's DFlash-2 block drafter runs beside the model with `--draft-model <file>` (and the server's `muse.json`
`args`).  The file is the official GGUF conversion from `ggml-org/Muse-Glimmer-1.5-30B-GGUF`:

```
dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf   (1.57 GB; Q8_0 is 2.96 GB, BF16 5.56 GB)
```

The drafter reads the model's residuals after layers 1, 13, 25, 37 and 49 (`fc` projects the five taps to the
model's width, normed by `hidden_norm`) into a sliding-window (2,048) ring per layer, and each draft round feeds a
block of 16 rows (the anchor token plus 15 mask tokens) through its five dense layers with the two-tap dynamic
convolutions around attention and the MLP.  Rows 1..15 are scored by the model's own output head and Meta's
candidate selector (`pred`/`succ` Q4_0 codebooks); a window of four tokens (three guesses) is the default for DFlash-2
because the target's 1-4-column products take the interleaved small-batch kernels (`native_mmvq_il`, bitwise equal to
`native_mmvq`), while 5-8 columns fall back to the slower plain path.  `STRATA_POLY_DFLASH_WINDOW=2..8` changes the
window (8 takes up to seven guesses), `STRATA_MMVQ_IL_WIDE=1` allows the interleaved kernels for 5-8 columns too, and
`STRATA_MMVQ_IL=0` turns them off.  The model verifies every guess, so the output is the same as without the drafter.
The weights stay in VRAM (~1.6 GiB for the Q4_0 file), so a 16 GB card with Q3_K_M + `--kv q8_0` fits the drafter
only at short-to-medium contexts; without it, `--window 1` turns guessing off.  A restored conversation state
resets the drafter's rings (they are not part of the saved state); its next guesses fill from the new context, and
correctness is unchanged.  The drafter needs one card.

With `--batch N` on one card the batch slots get speculative decoding too (like the Strata engine's
`--batch-mtp`): every sequence has its own DFlash rings, copied with the conversation when a slot is admitted or
handed back, and each active slot is fed one DFlash block per window.  A window carries the slot's current token and
up to as many guesses as fit beside the other active slots in `--window` rows (at most the DFlash block window; with
two slots and the default window, four rows each: the token and three guesses).  The target verifies all rows in one
`step`, each slot keeps the accepted prefix and emits the verified token after it, and the rejected rows are simply
written over by the next window.  The draft rings take about 40 MiB of VRAM per sequence (five layers of 2,048-row
K/V fp16 rings) plus the block's weights; the output tokens are the same as without guesses, as in the solo path.

### Control vectors

`strata-poly` applies llama.cpp control vectors to Muse-Glimmer's residual stream after each layer's FFN write
(`direction.<l>` F32 tensors of 6,656 values, `general.architecture = controlvector`):

```
--control-vector-scaled /path/Muse-Glimmer-1.5-30B-refusal-direction.gguf:1.0 \
--control-vector-layer-range 1 51 --cvec-mode project --cvec-dir per-layer
```

`--control-vector FILE` means scale 1; several comma-separated `FILE:SCALE` entries sum.  `project` (the default)
does `h -= s (h.v) v` with `v` the unit direction and `s` its norm after scaling; `add` does `h += d`.
`--control-vector-layer-range A B` bounds the steered layers (default 1..last), and `--cvec-dir single:L` uses one
layer's direction for the whole range.  `STRATA_POLY_CVEC=0` ignores the flags for an A/B.  Only Muse-Glimmer is
supported; the draft layers of DFlash-2 are not projected (the target verifies every draft), and the projection is
part of the recorded layer graphs.  A vector fitted on a different quant (the `alesha-pro` vector was fitted on
INT4 Q4_K) can be tried on another GGUF, but check refusals and quality.

### LoRA adapters

`--lora /path/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` applies a llama.cpp LoRA adapter (`general.type = adapter`,
`adapter.type = lora`, F32 rank-1 `lora_a`/`lora_b` tensors) to the Muse-Glimmer matrices `attn_output` and `ffn_down`
of every layer and to `token_embd`; other targets are refused.  `--lora-scaled FILE:SCALE` multiplies the adapter by
SCALE (the adapter's `adapter.lora_alpha` is honoured; scalar rank-1 scale = SCALE * alpha); `STRATA_POLY_LORA=0`
ignores the flag for an A/B.  The low-rank delta is added to the linear's output in `lin()` (both decode and prompt
paths, including recorded graphs) and to the token embedding lookup; it costs about 9 MiB of VRAM and one small
kernel per target.  AtomicChat's refusal LoRA is for a standard GGUF (such as ISTA's `IQ3_S`): do not combine it with
the AtomicChat Uncensored files, which already have the same edit baked in at strength 1.1.  The DFlash-2 draft
layers are not adapted (the target verifies every draft), and image rows are injected directly (no token-table
LoRA).  The rank-1 path assumes the adapter's rank-1 tensor layout; other ranks or unsupported target names are
refused at load with a message.

### Vision

The model's chat template writes `<|patch|>` for a picture; as Meta's `MuseGlimmerProcessor` does, the server turns
it into `<|image_start|>`, one `<|patch|>` per image row, and `<|image_end|>`, and the engine puts the encoder's
rows at those positions (ordinary sequential positions; Muse has no M-RoPE).  The picture encoder is the official
`mmproj` GGUF, for example
[`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/blob/main/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf)
(2.06 GB, 1.91 GiB; the BF16 one is 3.85 GB and the encoder is independent of the text quant):

The mmproj's `clip.vision.projector_type` is `muse-glimmer-1.5`; the engine's llama.cpp pin only knows the earlier
`muse-glimmer` projector, so build `strata-vision` from a llama.cpp checkout with `PROJECTOR_TYPE_MUSE_GLIMMER_1_5`
(commit `d01252fb5e5a`, 2026-12-19, or newer), apart from the engine's checkout:

```
cd third_party
wget https://github.com/ggml-org/llama.cpp/archive/d01252fb5e5a67f1536cf58ee79f45c1c01a7a66.zip
unzip -q d01252fb5e5a67f1536cf58ee79f45c1c01a7a66.zip
mv llama.cpp-d01252fb5e5a67f1536cf58ee79f45c1c01a7a66 llama.cpp-d01252f
cd ..
cmake -S tools/vision -B build-vision-poly -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_DIR=$PWD/third_party/llama.cpp-d01252f -DSTRATA_VISION_CUDA=OFF
cmake --build build-vision-poly --target strata-vision -j$(nproc)
```

Point `muse.json`'s `"vision"` section at the encoder and the text model (the encoder opens the text model
vocab-only, so it reads the same GGUF), and keep `"gpu": false` on a 16 GB card: the Q8_0 encoder's 1.91 GiB is
tight beside the model, DFlash-2 and a 130K q8 KV cache, while the CPU encoder uses RAM and no VRAM (`threads` is
its CPU thread count):

```json
"vision": {
  "exe": "build-vision-poly/bin/strata-vision",
  "mmproj": "/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
  "model": "/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf",
  "gpu": false
}
```

`gpu: true` (a CUDA build of `strata-vision`, `-DSTRATA_VISION_CUDA=ON`) keeps the encoder on the card and is
faster where its VRAM fits; `"max_tokens"` limits a picture's rows (Muse's default is up to 4,096).  Images are sent
as OpenAI `image_url` parts or Anthropic `image` blocks like any other multimodal model in this server.

### Benchmark sweep

`bench_sweep_muse.sh` is the Muse counterpart of `bench_sweep_decode.sh` for DeepSeek: it drives the same
`ab_patches.py capture` suites, backs up and restores `muse.json`, restarts the server per variant, compares each
knob against the production Muse baseline (`00-prod`, repeated as `01-prod-b`, drift controls `15`/`99`) and writes
`OUT_DIR/summary.md`.  `KNOBS_PRESET=decode` (default, `SUITE=decode`) sweeps the DFlash window, IL switches, lookup,
draft off and prompt-batch; `KNOBS_PRESET=prefill` (`SUITE=long` by default) sweeps `STRATA_POLY_FLASH128_Q8`, prompt
batch, graphs, fp16 KV at 32K and window 8 with wide IL.  Run one preset or both overnight with `night_muse.sh`:

```
chmod +x bench_sweep_muse.sh night_muse.sh
./night_muse.sh          # decode -> bench_sweep_muse, prefill -> bench_sweep_muse_prefill
# or one at a time:
KNOBS_PRESET=prefill SUITE=long ./bench_sweep_muse.sh
```

`ONLY=подстрока` selects variants (for example `ONLY=30-only-dflash-w8`), `FORCE=1` redoes captures,
`OUT_DIR`, `CONFIG`, `REPEAT`, `THINKING` and `API_KEY` override the defaults; `WARM_PASSES=0` avoids a full warmup
capture per sweep.  `bench/muse_bench.py` remains a lighter HTTP sweep with its own 4K/12K prompts and a compact
summary:

```
.venv/bin/python bench/muse_bench.py run --config muse.json --out bench/results/muse-sweep --rounds 2
.venv/bin/python bench/muse_bench.py summary --out bench/results/muse-sweep
```

## Limits

- Video is not read (the template's `<|video|>` is left as text); pictures use the `mmproj` encoder described in
  [Vision](#vision).
- No draft block in the model file itself; the DFlash-2 file above is the drafter.  Without it, answers go a token a
  step; `--window` only helps where the n-gram lookup repeats the prompt's own text.
- `--kv q8_0` is supported: keys and values are ggml Q8_0 (int8 codes and one fp16 scale a 32-value block); the
  window layers' rings stay fixed and the full layers grow with the context.  The FlashAttention-2 prompt path runs
  on fp16 caches; a q8 cache takes the cuBLAS dequantizing path, or `STRATA_POLY_FLASH128_Q8=1` makes the dim128
  FlashAttention-2 kernel fetch the q8 codes and scales and dequantize them into its shared fp16 buffers (still
  being measured; off by default).
- The dense weights cannot be split with the CPU: a file whose arena does not fit VRAM is refused at load with
  "no VRAM for the dense weights".
- Mixed i-quant GGUF files run as well (for example ISTA-DASLab's GSQ-RCO `IQ3_S`): a BF16 `token_embd` is read
  from the mapped file by the host dequantizer, and `IQ1_S`, `IQ1_M`, `IQ2_*`, `IQ3_*`, `IQ4_*`, `Q2_0` plus the
  K-quants have native decode kernels.  IQ1_S and Q2_0 matrices also take the MMQ prompt path; IQ1_M matrices use
  the multi-column native path on prompt batches (llama.cpp has no IQ1_M MMQ instance).
