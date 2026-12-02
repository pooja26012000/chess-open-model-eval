# Is Qwen3 0.6B ready for developers? A test against my chess GPT

This project checks whether **[Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)** is ready for developers to fine-tune, test and serve. It compares Qwen with **the 1.2-million-parameter chess GPT** I built from scratch in this repo. All GPU work ran on **one free Google Colab T4**.

> **Looking for the chess GPT itself?** Its build log, architecture, results and live demo are in [`GPT_FROM_SCRATCH.md`](GPT_FROM_SCRATCH.md). The model code is in [`src/`](src/).

Every number here comes from a Colab run. The result files are in [`open_model_eval/results/`](open_model_eval/results/). Anything we didn't run is marked **not run**. Anything we measured but lost is marked **not saved**.

## Results at a glance
- **Fine-tuning:** after 14.5 minutes of LoRA training, Qwen's legal move rate rose from **24.0% to 52.3%**.
- **Compared with my GPT:** my GPT scored **53.0%**, so the test can't tell which of the two is better.
- **Serving:** Qwen ran with vLLM, Ollama and SGLang on the T4. **vLLM was the fastest at every level we tested.**
- **Recommendation:** **keep my GPT for this chess task.** If you need Qwen, use **vLLM** on a T4 and check every move with a chess engine before showing it.

## How the project works
```mermaid
flowchart LR
    G["15,000 April 2026 Lichess games<br/>(my GPT's training data)"] --> T["Stage 1: LoRA fine-tune<br/>Qwen3 0.6B, float16,<br/>15-minute limit"]
    M["300 positions from<br/>May 2026 games"] --> E["Stage 1: evaluate<br/>my GPT, base Qwen,<br/>tuned Qwen"]
    T -->|adapter| E
    T -->|adapter| MG["Stage 2: merge<br/>adapter into Qwen"]
    MG --> V["Stage 2: vLLM 0.34.0<br/>1, 8, 32 at a time"]
    MG --> GG["Stage 3: GGUF f16<br/>(llama.cpp v1.1.0)"] --> O["Stage 3: Ollama 0.40.19<br/>1 at a time"]
    MG --> S["Stage 4: SGLang 1.0.0<br/>1, 8, 32 at a time"]
    E & V & O & S --> R["JSON results<br/>in Google Drive"]
```

## Setup
**What you need:** a Google account with Colab and Drive. **Everything runs in Colab, so you don't need to install anything on your computer.**

### 1. Add the input files to Drive
Upload these files from the original GPT project to `MyDrive/open_model_eval/inputs/`:
- `gpt_final.pt`: the trained GPT checkpoint
- `tokenizer.json`: the GPT tokenizer
- `games.pgn`: the 15,000 training games

`stage1.ipynb` checks their SHA-256 hashes before using them.

### 2. Run the notebooks in order
For each notebook:
1. In Colab, choose **File → Upload notebook**.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run the cells one at a time.

**Start every notebook except `stage1.ipynb` in a fresh runtime.** These notebooks check that the GPU is empty before they start, so earlier work doesn't affect the memory numbers.

| Notebook | What it does | Saves to Drive |
|---|---|---|
| [`stage1.ipynb`](open_model_eval/stage1.ipynb) | Builds the test positions, trains Qwen with LoRA, then evaluates all three models | `adapter/`, `results/positions.json`, `results/train.json` and `results/stage1.json` |
| [`stage2a_merge.ipynb`](open_model_eval/stage2a_merge.ipynb) | Checks Qwen's move reader, merges the adapter, then reloads the merged model and checks it | `merged/` and `results/merge.json` |
| [`stage2b_vllm.ipynb`](open_model_eval/stage2b_vllm.ipynb) | Installs vLLM separately, then runs the load test | `results/vllm.json` and `results/vllm.log` |
| [`stage3_ollama.ipynb`](open_model_eval/stage3_ollama.ipynb) | Converts the model to GGUF, runs Ollama and checks its moves, then runs the speed test | `results/ollama.json` and `results/ollama.log` |
| [`stage4_sglang.ipynb`](open_model_eval/stage4_sglang.ipynb) | Installs SGLang separately, then runs the same load test as vLLM within a 45-minute limit | `results/sglang.json` and `results/sglang.log`* |

\* In our run, Cell 6 replaced the completed `sglang.json` with a "not run" report after Cell 5 finished. The SGLang results here come from the numbers Cell 5 printed in Colab. They're saved in [`results/sglang_cell5_output.json`](open_model_eval/results/sglang_cell5_output.json), and `sglang.log` shows that the run finished. Cell 6 now stops if Cell 5 already saved results ([#34](open_model_eval/PROBLEM_LOG.md)).

All notebooks and documents are in [`open_model_eval/`](open_model_eval/). Every problem we found is listed in [`PROBLEM_LOG.md`](open_model_eval/PROBLEM_LOG.md). For readiness checks and product requirements, see [`LAUNCH_READINESS.md`](open_model_eval/LAUNCH_READINESS.md).

## Stage 1: Fine-tuning and evaluation

### How we tested the models
- **Test positions:** we used 300 positions from **May 2026** Lichess games, one position per game. The games were filtered the same way as the training data, with players rated 1600–2200 and no bots. These games came after both training sets and after Qwen3's release.
- **No training overlap:** the code checked that no test game ID was in the training data. It also skipped any test history that started a training game.
- **Same test for every model:** each model got the same move history, with no chat prompt. They used the repo's top-k sampling function, with **k = 10**, **temperature 1.0**, **12 new tokens** and the same random seeds.
- **Scoring:** we read each predicted move without checking the board. `python-chess` then scored it as **legal**, **not allowed on that board**, **unclear**, or **not a valid move format**.
- **Move reader check:** we tested the move readers on real moves. The GPT reader got 211,197 out of 211,197 right, and the Qwen reader got 5,000 out of 5,000 right.

### Training
| Setting or result | Value |
|---|---|
| Method | LoRA: r 16, alpha 32, all linear layers; TRL `SFTTrainer` |
| Precision | Base weights in float16 (checked); LoRA weights in float32 |
| Trainable weights | 10,092,544 |
| Batch size and maximum length | 4 games per step, up to 512 tokens each |
| Learning rate | 2e-4, constant after 20 warm-up steps |
| Training time | **870.7 s**, stopped by the 14.5-minute limit |
| Steps | 1,307 of 3,750 |
| Games used | 5,228 of 15,000 (34.9% of one pass) |
| Training loss | 1.4206 → 0.8286 |
| Peak GPU memory | 5.93 GB, measured as PyTorch allocated memory |
| Versions | PyTorch 2.14.1+cu130, Transformers 5.22.1, PEFT 0.21.2, TRL 1.19.0, Accelerate 1.15.0, Datasets 4.8.5, chess 1.11.2 |

### Legal moves in 300 test positions
| Model | Parameters | Legal moves | Legal rate | 95% confidence range | Same move as human |
|---|---:|---:|---:|---:|---:|
| My GPT (chess only) | 1,202,430 | 159 | **53.0%** | 47.3–58.6% | 43 (14.3%) |
| Base Qwen3 0.6B | About 0.6B | 72 | **24.0%** | 19.5–29.1% | 4 (1.3%) |
| Tuned Qwen3 0.6B | About 0.6B + 10.1M LoRA | 157 | **52.3%** | 46.7–57.9% | 33 (11.0%) |

| Model | Not allowed on that board | Unclear which piece moves | Not a valid move format |
|---|---:|---:|---:|
| My GPT | 132 | 1 | 8 |
| Base Qwen | 211 | 0 | 17 |
| Tuned Qwen | 130 | 4 | 9 |

## Stages 2–4: Serving
After the adapter was merged into Qwen, the merged model chose the same most likely next token in **20 of 20** practice positions. The average difference in scores (logits) was 0.0046, and the largest was 0.0391. The merged model is 1.20 GB.

### How we tested serving
- **Same test:** every server used the same 64 test prompts, top-k 10 and temperature 1.0, with up to 64 tokens per reply.
- **Warm-ups:** vLLM and SGLang ran warm-ups first, at 1, 8 and 32 requests at a time. The results come from the next run of **64 requests at each level**.
- **Fair settings:** vLLM and SGLang made exactly 64 tokens per reply. Both turned off prefix caching, ignored Qwen's saved sampling settings and could use up to 80% of the GPU.
- **Latency:** this is the time to get the full reply from a client in the same Colab session. Output tokens per second counts all replies together.

### Load test results
| Server | Requests at a time | Median latency | Slowest | Output tokens per second | Peak GPU memory |
|---|---:|---:|---:|---:|---:|
| **vLLM 0.34.0** | 1 | **0.50 s** | 0.57 s | **126.2** | 11,823 MB |
| | 8 | **0.92 s** | 1.02 s | **559.3** | 11,823 MB |
| | 32 | **2.31 s** | 2.53 s | **871.7** | 11,823 MB |
| **SGLang 1.0.0** | 1 | 0.79 s | 0.94 s | 80.2 | 12,825 MB |
| | 8 | 1.66 s | 1.81 s | 307.8 | 12,825 MB |
| | 32 | 8.22 s | 11.69 s | 248.5 ⚠️ | 12,825 MB |
| **Ollama 0.40.19** | 1 | 0.63 s (all) / 0.64 s (64-token replies) | 0.68 s | 100.5 | 1,413 MB |
| | 8 | Not run | Not run | Not run | Not run |
| | 32 | Not run | Not run | Not run | Not run |

⚠️ **SGLang's 32-at-a-time result may be unreliable.** Its warm-up at 32 requests at a time reached **427.1 output tokens per second**, with a **4.77 s** median. The full test was 42% slower overall, with a 72% longer median. **SGLang prepared decode CUDA graphs only for 1, 2, 4 and 8 requests at a time.** In `sglang.log`, decode lines with 9 or more running requests show `cuda graph: False`. This could help explain the slower result, but **we didn't test it**. We also ran each level only once.

### Server details
| | vLLM | Ollama | SGLang |
|---|---|---|---|
| Versions | vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, CUDA 13.0 | Ollama 0.40.19; GGUF converted with llama.cpp v1.1.0 | SGLang 1.0.0, sglang-kernel 0.4.11, FlashInfer 0.7.4, PyTorch 2.14.1, Transformers 5.19.0, CUDA 13.0 |
| Runs on the T4 | ✅ Yes | ✅ Yes | ✅ Yes, with T4 fallback settings |
| Model format | Merged safetensors, float16 | GGUF f16, 1.20 GB, converted in 19.7 s | Merged safetensors, float16 |
| Attention and sampling | `TRITON_ATTN`; FlashInfer sampling switched to its fallback because the T4's compute capability is 7.5 | All 29 layers in GPU memory | `triton` attention and `pytorch` sampling, confirmed in the server log |
| Model weights in GPU memory, from the server log | 1.12 GiB, loaded in 13.58 s | 1,337,993,461 bytes, as reported by `/api/ps` | 1.18 GB, loaded in 5.24 s |
| KV cache, from the server log | 9.52 GiB; 89,088 tokens | Not reported | 10.36 GB (K 5.18 + V 5.18); 96,912 tokens |
| CUDA graphs | 51 piecewise + 35 full | Not applicable | Prefill: 42 sizes in **167.44 s**; decode: 1, 2, 4 and 8 requests only |
| Server startup time | **170.1 s**, until `/health` worked | Not measured separately | **About 240 s** from launch (21:03:36) to "ready" (21:07:36). The notebook's measurement wasn't saved. |
| First request | 3.64 s, before warm-up | **83.26 s**, including 61.41 s to load the model | Not saved |
| Moves match the merged model | Not checked | 20 of 20 most likely moves | Not checked |
| Full 64-token replies | 64 of 64 | 52 of 64; Ollama can't force exactly 64 | 64 of 64 |
| Time for the stage | Not timed | Not timed | 13.4 of 45 minutes |

These server logs report memory in different units: vLLM uses GiB, and SGLang uses GB. All three tests ran on the same Tesla T4 with driver 580.82.07.

## Limitations
- **The chess test is narrow:** it uses one sampled prediction per position, with one set of seeds. Very long games are left out because my GPT can only read 128 tokens. Qwen got plain move text, so **we didn't test its chat ability**.
- **The training was different:** Qwen saw 34.9% of the games once. My GPT is probably the **10K-step checkpoint**, because the download time and loss fit that run. The file doesn't record the step count, though, so this isn't proven. This compares the two training setups, not which type of model is better.
- **Top-k isn't the same for both tokenizers:** my GPT and Qwen split moves differently, so top-k 10 doesn't give them the same choice of moves.
- **Each server test ran once:** we used one T4, in one Colab session. Latency doesn't include internet delays, and the replies are longer than one chess move.
- **GPU memory isn't the minimum:** vLLM and SGLang could use up to 80% of the GPU, mostly for their caches. Ollama's 1,413 MB was its peak total GPU use, but we didn't test lower limits.
- **The server tests don't match exactly:** we tested Ollama only one request at a time, and 12 of its 64 replies were shorter than 64 tokens. SGLang used its T4 fallback settings, so **we didn't test its default settings**.
- **No chess quality check through the servers:** only Ollama was compared with the merged model, on 20 positions. We didn't test legal moves again through any server.
- **Some SGLang data was lost:** its saved JSON was replaced after the run. Its load test numbers come from Cell 5's output in Colab. Its startup time comes from the log timestamps, and its first request time and example replies weren't saved ([#34](open_model_eval/PROBLEM_LOG.md)).

## Deployment recommendation
1. **For predicting chess moves, keep my GPT.** It scored **53.0%** legal moves, which is about the same as tuned Qwen's **52.3%**. My GPT also has about 500 times fewer weights. Its checkpoint is 5.9 MB, while the merged Qwen model is 1.20 GB. **We didn't run a speed or memory test for my GPT.**
2. **Always check model moves with a chess engine.** All three models gave illegal moves in about half the positions or more, so a product must check every move with `python-chess` before showing it.
3. **If you need Qwen on a T4, use vLLM.** It was the fastest at 1, 8 and 32 requests at a time. Use **8 at a time** if users are waiting: it was 4.4 times faster overall than 1 at a time, with a 0.92 s median latency. It took 170.1 s to start, so start the server and send warm-up requests before users arrive.
4. **Use Ollama for one local user, and load the model first.** It worked with one request at a time and used the least GPU memory in our tests. Its first request took 83.26 s.
5. **Don't use SGLang on a T4 based on these results.** It needed fallback settings, was slower than vLLM at every level, took about 240 s to start, and gave an unreliable result at 32 requests at a time.
