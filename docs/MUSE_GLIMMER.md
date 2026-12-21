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
- The base model also has a vision encoder (ViT-G/14); the engine reads text only and ignores the `mmproj` file.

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

## Limits

- Text only: the `mmproj` vision encoder is not read.
- No draft block (the file has none), so answers go a token a step; `--window` only helps where the n-gram lookup
  repeats the prompt's own text.
- `--kv q8_0` is not wired for this architecture (fp16 caches only).
- The dense weights cannot be split with the CPU: a file whose arena does not fit VRAM is refused at load with
  "no VRAM for the dense weights".
