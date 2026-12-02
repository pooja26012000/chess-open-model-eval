# Launch readiness: Qwen3 0.6B on a free Colab T4

This checks whether **Qwen3 0.6B** is ready for developers to fine-tune, test and serve. It uses a chess next-move task and compares Qwen with my 1.2M-parameter chess GPT.

**Every number here was measured.** Anything we didn't run is marked **not run**. Anything we measured but lost is marked **not saved**. The result files are in [`results/`](results/). For the full results, see [`README.md`](../README.md). For every problem we found, see [`PROBLEM_LOG.md`](PROBLEM_LOG.md).

## Verdict
| Question | Answer |
|---|---|
| Can developers fine-tune Qwen on a free T4? | **Yes, with workarounds.** It worked after we removed an incompatible Colab package and set fp16 manually. |
| Did fine-tuning help on this task? | **Yes.** Legal moves rose from **24.0% to 52.3%** after 870.7 s of LoRA training. |
| Is tuned Qwen better than my chess GPT? | **We couldn't tell.** Tuned Qwen scored **52.3%** and my GPT scored **53.0%**. Their 95% confidence ranges mostly overlap. |
| Can it be used to choose chess moves without checking them? | **No.** It gave illegal moves or invalid move text in **143 of 300** positions. |
| Can developers serve it on a T4? | **Yes, with vLLM, Ollama and SGLang.** SGLang needed fallback settings, and Ollama was tested only one request at a time. |

## Model summary
| | Qwen3 0.6B, fine-tuned | My chess GPT |
|---|---|---|
| Source | [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B), revision `c1899de` | Built from scratch in this repo |
| Size | About 0.6B parameters. LoRA trained **10,092,544** extra parameters. | **1,202,430** parameters |
| Tokenizer | Qwen's general-purpose tokenizer | A 1,534-token tokenizer made for chess |
| Context length used | Up to 512 tokens in training, and 1,024 for serving | 128 tokens, which is its limit |
| Chess training data | 5,228 of the same 15,000 April 2026 games, seen once | All 15,000 games; probably the 10K-step checkpoint, but not proven |
| Model files | Merged safetensors: **1.20 GB**; GGUF f16: **1.20 GB**; LoRA adapter: **40.4 MB** | Checkpoint: **5.9 MB** |
| Legal moves in 300 test positions | **52.3%** (base Qwen: 24.0%) | **53.0%** |

## Hardware we measured
All tests used **one Tesla T4 with 15,360 MiB of memory** in free Colab.

| Task | What we measured | Result |
|---|---|---|
| LoRA fine-tuning | Peak GPU memory allocated by PyTorch | **5.93 GB** |
| LoRA fine-tuning | Training time | **870.7 s** for 1,307 steps, stopped by the time limit |
| Evaluation | Time for 300 positions | My GPT: 32.7 s; base Qwen: 148.8 s; tuned Qwen with the LoRA adapter: 277.2 s. **Don't use these to compare speed.** Qwen ran without its usual cache. |
| vLLM serving | Peak total GPU memory, with an 80% limit | **11,823 MB**. The log reports 1.12 GiB for model weights and a 9.52 GiB KV cache. |
| SGLang serving | Peak total GPU memory, with an 80% limit | **12,825 MB**. The log reports 1.18 GB for model weights and a 10.36 GB KV cache. |
| Server startup | Time until the server was ready | vLLM: **170.1 s**. SGLang: **about 240 s** from log timestamps, including 167.44 s to prepare prefill CUDA graphs. Ollama: 61.41 s to load the model on the first request. |
| Ollama serving | Peak total GPU memory | **1,413 MB**, with all 29 layers in GPU memory |
| Disk space | Merged model / GGUF / adapter | **1.20 GB / 1.20 GB / 40.4 MB** |
| Minimum GPU memory needed | Lower memory limits | **Not run.** vLLM and SGLang set aside cache memory, so their numbers aren't minimums. |
| CPU only | Serving without a GPU | **Not run** |
| My GPT on a GPU | Speed and memory | **Not run** |

## Readiness checklist
✅ = worked; ⚠️ = worked, but with a workaround or limitation; ❌ = not ready; **Not run** = not tested.

### Fine-tuning
| Check | Status | Evidence |
|---|---|---|
| Loads from Hugging Face without a token | ✅ | Downloaded from the public repo at a fixed revision |
| LoRA training works with Transformers, PEFT and TRL on a T4 | ⚠️ | It worked after we uninstalled Colab's `torchao` 0.10.0 because PEFT 0.21.2 rejected it ([#12](PROBLEM_LOG.md)) |
| Training uses float16 | ⚠️ | TRL 1.19.0 uses bf16 unless fp16 is set. We checked that the base weights were float16 ([#7](PROBLEM_LOG.md)). |
| Training fits within 15 minutes on a T4 | ⚠️ | It stopped at 870.7 s, after 34.9% of one pass through the games ([#14](PROBLEM_LOG.md)) |
| The adapter saves and reloads | ✅ | The 40.4 MB adapter was saved to Drive and reloaded for evaluation |
| The adapter merges into Qwen | ✅ | The merged model chose the same most likely token in 20 of 20 positions. The largest logit difference was 0.0391. |
| Full fine-tuning, QLoRA or bf16 training | **Not run** | — |

### Evaluation
| Check | Status | Evidence |
|---|---|---|
| Test games are separate from training games | ✅ | We used May 2026 games, checked game IDs and skipped any history that started a training game ([#3](PROBLEM_LOG.md)) |
| Moves are read without checking legality | ✅ | GPT reader: 211,197 of 211,197 correct; Qwen reader: 5,000 of 5,000 correct ([#4](PROBLEM_LOG.md), [#17](PROBLEM_LOG.md)) |
| Every model gets the same prompts and sampling settings | ⚠️ | All used the same function, but top-k 10 gives different move choices with different tokenizers ([#9](PROBLEM_LOG.md)) |
| Fine-tuning made a clear difference | ✅ | Base Qwen: 24.0% (19.5–29.1%). Tuned Qwen: 52.3% (46.7–57.9%). The ranges don't overlap. |
| Tuned Qwen beats my GPT | ❌ | 157 legal moves vs 159. **We couldn't tell which is better** ([#16](PROBLEM_LOG.md)). |
| Safe to use without checking moves | ❌ | 47.7% of tuned Qwen's predictions weren't legal moves |
| Long games, chat prompts and more than one sample per position | **Not run** | Positions were limited to my GPT's 128-token context ([#5](PROBLEM_LOG.md), [#10](PROBLEM_LOG.md)) |

### Serving
| Check | Status | Evidence |
|---|---|---|
| vLLM runs on a T4 | ✅ | vLLM 0.34.0 ran from its own environment. At 1, 8 and 32 requests at a time, it made **126.2, 559.3 and 871.7** output tokens per second. |
| vLLM uses a working attention option on a T4 | ✅ | The log shows `TRITON_ATTN`. FlashInfer sampling switched to its fallback because the T4's compute capability is 7.5 ([#18](PROBLEM_LOG.md)). |
| Converts to GGUF without changing results | ✅ | `rope_theta` stayed 1000000, and Ollama matched the merged model in 20 of 20 positions. We had to use Qwen's original settings and tokenizer files ([#23](PROBLEM_LOG.md), [#24](PROBLEM_LOG.md)). |
| Ollama runs on a T4 | ✅ | All 29 layers were in GPU memory. It made **100.5** output tokens per second, one request at a time. |
| Ollama with 8 or 32 requests at a time | **Not run** | — |
| SGLang runs on a T4 | ⚠️ | SGLang 1.0.0 ran with `--attention-backend triton --sampling-backend pytorch`, and the log confirms it ([#29](PROBLEM_LOG.md)) |
| SGLang's default settings | **Not run** | — |
| Stable results with many requests at once | ⚠️ | SGLang at 32 requests at a time was **248.5** tokens per second in the full test, but **427.1** in its warm-up. Its decode CUDA graphs only covered 1, 2, 4 and 8 requests at a time. **The cause wasn't confirmed** ([#33](PROBLEM_LOG.md)). |
| Fast startup and first request | ❌ | Startup: vLLM **170.1 s**, SGLang **about 240 s**. First request: Ollama **83.26 s**, including 61.41 s to load; vLLM **3.64 s** before warm-up; SGLang **not saved** ([#22](PROBLEM_LOG.md), [#28](PROBLEM_LOG.md), [#34](PROBLEM_LOG.md)). |
| Results are saved safely | ⚠️ | SGLang's completed JSON was replaced by a "not run" report. We recovered the load test numbers from Cell 5's output, and the log shows the run finished ([#34](PROBLEM_LOG.md)). |
| Quantized models, such as 8-bit or 4-bit | **Not run** | — |
| Sending requests from another computer | **Not run** | All requests came from the same Colab session |

## Problem log summary
The full log has **34 entries**. These are the problems most likely to affect a developer:

| Area | Problem | Fix or effect | Log # |
|---|---|---|---|
| Packages | Colab's PEFT 0.21.2 stopped with an error because of `torchao` 0.10.0 | Uninstall `torchao` | 12 |
| Packages | vLLM, SGLang and the GGUF converter each needed different PyTorch or Transformers versions | Install each in its own environment | 19, 23, 31 |
| Precision | TRL uses bf16 unless fp16 is set, but the T4 doesn't support bf16 | Set `fp16=True, bf16=False` | 7 |
| Conversion | A version mismatch could have changed `rope_theta` without showing an error | Use Qwen's original settings and tokenizer files, then check `rope_theta` and the model's moves | 23, 24 |
| Hidden defaults | Qwen's saved sampling settings, Ollama's defaults and thinking mode, and prefix caching could change results | Set every option for each server | 8, 21, 25, 30 |
| GPU support | FlashAttention and FlashInfer aren't usable on a T4 | Use Triton attention, or fallback settings for SGLang | 18, 29 |
| Slow starts | vLLM took 170.1 s to start, and SGLang took about 240 s. The first Ollama request took 83.26 s, and the first vLLM requests were slow. | Start the server, load the model and send warm-up requests before users arrive | 22, 28 |
| Unstable results | SGLang was 42% slower at 32 requests at a time than its warm-up. Its decode CUDA graphs only covered 1, 2, 4 and 8 requests. | Cause not confirmed | 33 |
| Lost results | Cell 6 replaced SGLang's completed `sglang.json` | Recovered the numbers from Cell 5's output. Cell 6 now stops if results already exist. | 34 |
| Task quality | Tuned Qwen didn't give a legal move in 143 of 300 positions | Check every move with a chess engine | 16 |
| Colab | "Unable to connect to the runtime" | It connected again, but the cause is unknown | 11 |

## Three product requirements from the problem log
### 1. A tested T4 setup for fine-tuning and serving
**Problem:** most of our time went to package problems:
- PEFT stopped because Colab had an old `torchao` version (#12).
- TRL tried to use bf16 on a GPU without bf16 support (#7).
- vLLM, SGLang and the GGUF converter each needed different PyTorch or Transformers versions (#19, #23, #31).
- We had to choose attention and sampling options for each server (#18, #29).

**Requirement:** provide a fixed, tested setup for each supported GPU, including the T4. It should cover fine-tuning, merging, vLLM, GGUF and Ollama, and SGLang.

**Done when:**
- Each setup runs from a fresh free Colab T4 session with one install command and no manual fixes.
- Each setup states the attention option and precision it uses.
- An automated check reruns every setup whenever a package version changes.

### 2. A built-in check after merging and converting
**Problem:**
- Merging and converting changed the model files and package versions.
- A version mismatch could have set `rope_theta` incorrectly without showing an error (#23).
- We had to write our own checks to show that the merged and GGUF models made the same choices as the adapter version (#24, #17).

**Requirement:** provide one command that compares a merged or converted model with the original adapter version on a fixed set of prompts. It should report:
- How often their most likely tokens match
- Their largest logit difference
- Any important settings that don't match, such as `rope_theta`, the end-of-reply token and the tokenizer

**Done when:**
- Merging and GGUF conversion stop with a clear error if a setting is wrong.
- The command reports a token match rate, using a limit chosen in advance. In this project, the result was 20 of 20.

### 3. Faster, predictable first requests and stable speed
**Problem:**
- vLLM took 170.1 s to start, and SGLang took about 240 s, including 167.44 s to prepare CUDA graphs.
- Ollama's first request took 83.26 s (#28).
- vLLM's first requests were slower than later ones (#22).
- SGLang was 42% slower at 32 requests at a time than in its warm-up. Its decode CUDA graphs only covered 1, 2, 4 and 8 requests (#33).

**Requirement:** each serving setup should:
- Have a readiness check that only passes after the model is loaded and warmed up for the planned number of requests at a time.
- Publish a load test on a T4 with several runs, showing median, slowest and range of results.

**Done when:**
- Once the readiness check passes, the first user request is about as fast as the median from the load test, using a limit chosen in advance.
- Running the same test several times gives tokens per second within a range chosen in advance.

## Not saved
These SGLang details were measured, but were lost when Cell 6 replaced `sglang.json` ([#34](PROBLEM_LOG.md)):
- The startup time measured by the notebook. The log timestamps show about 240 s instead.
- The first request time
- The example replies

**Versions:**
- **vLLM:** 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, CUDA 13.0
- **SGLang:** 1.0.0, sglang-kernel 0.4.11, FlashInfer 0.7.4, PyTorch 2.14.1, Transformers 5.19.0, CUDA 13.0
- **Ollama:** 0.40.19, with the GGUF file converted using llama.cpp v1.1.0

All three tests used the same Tesla T4 with driver 580.82.07.
