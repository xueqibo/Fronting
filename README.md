# Fronting for Long-Context Decoding
## Prioritizing Strong Keys to Skip Weak Value Tiles

**Xu Junde · Qiu Guozhi · Cai Shengnan · Xue Qibo**

Group 10 · [CSCI5540 Machine Learning Systems](https://github.com/henryhxu/CSCI5540/tree/main#project) · The Chinese University of Hong Kong · Fall 2026

Fronting uses the previous decode step to put promising keys first in a logical page table. Each split-KV thread block reads the same short prefix to initialize its pruning maximum. Only one block accumulates the prefix values. This lets later blocks skip weak value tiles while preserving the physical KV cache and rotary positions.

This repository contains the CUDA and Triton implementation, correctness checks, benchmark drivers, and scripts to produce the tables and figures in the report. All commands below start in the directory containing [reproduce.py](reproduce.py). Clone this repository or extract the source ZIP, then open a Bash shell in that directory.

## Choose a starting point

| Goal | What you need | Steps |
| --- | --- | --- |
| Inspect the paper figures and tables | Python 3.12 on a CPU | [Offline reproduction](#offline-reproduction) |
| Compile and run the method without model downloads | Linux and one NVIDIA GPU | [GPU setup](#gpu-setup), then [kernel checks](#kernel-checks) |
| Measure the FA2 baseline | The same GPU environment, no model | [Table 1](#table-1--synthetic-attention) |
| Run the paper workloads | The GPU environment and the relevant Qwen3 weights | [Inputs](#model-and-dataset-inputs), then [experiment commands](#experiment-commands) |

The measurements in the report came from **RTX 5090 GPUs with 32 GiB each**. The one-GPU path runs the methods sequentially. The two-GPU path reproduces the paired GovReport layout. Both paths keep the original batch size and context lengths. A different card can be useful for checking the implementation. Record its model alongside any new timings.

## Offline reproduction

This path reads [reference/summary.json](reference/summary.json) and two small Figure 2 CSVs. It performs no model inference, CUDA compilation or timing. After the Python packages are installed it works offline.

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -p 'test_*.py' -v
python reproduce.py figures --output runs/reference
ls runs/reference/figures
cat runs/reference/tables.md
deactivate
```

Expect five PDFs, `tables.md` with Tables 1–3 and a C3 breakdown, and `summary.json` with `"origin": "reference"`. Figures 1 and 3 are explanatory drawings. Figure 2 uses the recorded diagnostic exports. Figures 4 and 5 use the recorded per-layer and per-batch measurements. The Markdown tables retain more digits than the typeset paper.

Every invocation requires a **new output directory**. Omit `--output` on subsequent runs to create `runs/<timestamp>-<stage>/` automatically. A failed command keeps its partial files for inspection. Do not reuse a partial directory.

## GPU setup

### 1. Check the host

Use x86-64 Linux with Bash, Git, Python 3.12 including `venv` and development headers, a CUDA-compatible C++ compiler, an NVIDIA driver and the CUDA Toolkit. Use a path without spaces for the checkout and build cache. Run setup and the tests inside the GPU allocation.

```bash
python3.12 --version
git --version
c++ --version
nvidia-smi
nvcc --version
df -h .
```

The [PyTorch wheel](https://pytorch.org/get-started/previous-versions/) provides CUDA 12.8 runtime libraries. FlashInfer compiles local kernels with `nvcc`. On the RTX 5090 use **CUDA Toolkit 12.9**. The [pinned FlashInfer architecture check](https://github.com/flashinfer-ai/flashinfer/blob/69ff11fc4954396d98326656dc85debd2223f637/flashinfer/compilation_context.py#L60-L76) requires at least 12.9 for SM 12.x. Check `nvcc --version` separately from the driver information in `nvidia-smi`. For a toolkit installed under `/usr/local/cuda-12.9`, set the following variables in the current shell.

```bash
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDA_HOME/bin/nvcc" --version
```

**Course cluster.** Connect from a CSE IP or VPN and log in with `ssh linux1-15`. The [course instructions](https://github.com/henryhxu/CSCI5540/tree/main#gpu-resources) give the following interactive allocation. Keep the scheduler's `CUDA_VISIBLE_DEVICES` setting. Check the available card and toolkit inside the allocation.

```bash
export SLURM_CONF=/opt1/slurm/gpu-slurm.conf
srun --account gpu --qos csci5540 -p csci5540 --gres=gpu:1 --pty /bin/bash
```

For a 24 GiB RTX 3090, start with `smoke`, `verify` and `table1`. The full GovReport configuration peaked at about **25.9 GiB** of allocated GPU memory in the original pilot. A 24 GiB card cannot hold that allocation. Multiple cards run independent methods, each with its own complete model and cache.

### 2. Install and patch FlashInfer

Use a fresh environment. The first setup needs network access to GitHub, PyPI and the PyTorch wheel index.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
bash setup.sh
```

[setup.sh](setup.sh) fetches [FlashInfer 0.6.18 at commit 69ff11f](https://github.com/flashinfer-ai/flashinfer/tree/69ff11fc4954396d98326656dc85debd2223f637) into `third_party/flashinfer/`, initializes CUTLASS, CCCL and spdlog, and applies the [FA2 patch](kernels/flashinfer.patch) with both CUDA helpers. It installs `torch==2.11.0+cu128`, `triton==3.6.0`, `transformers==4.57.6` and the remaining [dependencies](requirements.txt) with the patched checkout in editable mode. Unused expert-parallel components are disabled. The last check verifies that FlashInfer sees this checkout's header and prints the GPU and package versions.

Keep the checkout in place. In each new shell, activate `.venv` and select the same CUDA toolkit. The setup script accepts the original or already patched header and stops if it detects other edits to that header.

### 3. Kernel checks

```bash
python reproduce.py smoke
python reproduce.py verify
```

**The first call compiles the kernels just in time.** It can take several minutes. The smoke workload exercises FlashInfer FA2, Triton split-KV attention, stable reordering and page append on 513 keys. It checks zero-pruning output against dense FA2 and compares the instrumented and timed paths. Look for `Completed smoke`.

`verify` runs four suites covering candidate collection, an independent FP32 reference, ragged batch decoding, and chunked prefill with a tiny randomly initialized Qwen3 model. It writes four validation JSON files under the run's `verify/` directory and prints `Completed verify` on success. Both commands work without pretrained weights or GovReport. Leave Python assertions enabled.

For memory checking, install NVIDIA Compute Sanitizer and run the suites under memcheck. This takes longer and is separate from performance measurements.

```bash
compute-sanitizer --version
python reproduce.py memcheck
```

## Model and dataset inputs

| Workload | Inputs | How they are obtained |
| --- | --- | --- |
| C1, C2, C4 | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) | Pinned model revision in [qwen3-8b.json](configs/qwen3-8b.json), local [text](data/tinyshakespeare.txt) |
| C3 | Same model and ten [GSM8K](https://huggingface.co/datasets/openai/gsm8k) training prompts | [Token IDs and source indices](data/gsm8k16k.json) for 892 distinct problems |
| Figure 2 and Table 3 | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [GovReport](https://huggingface.co/datasets/ccdv/govreport-summarization) | Model and test Parquet revisions in [qwen3-4b.json](configs/qwen3-4b.json) |

On a connected machine, the requested stage downloads its inputs through Hugging Face Hub. Set `HF_HOME` before the first call if you want to choose the cache location. For an offline compute node, the following optional step fills a shared cache on a connected machine with the Python dependencies installed. Keep `HF_HOME` pointed at the same directory on both machines.

```bash
export HF_HOME="$PWD/.cache/huggingface"
python - <<'PY'
from huggingface_hub import snapshot_download
from scripts.govreport import reports
from scripts.models import assets

for size in ("4b", "8b"):
    config = assets(size)
    snapshot_download(config["model_id"], revision=config["model_revision"],
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
print("GovReport test rows", reports().num_rows)
PY
export HF_HUB_OFFLINE=1
```

If you already have complete local model snapshots, export `QWEN3_4B_PATH` or `QWEN3_8B_PATH` with the corresponding directory containing the model configuration, tokenizer and all weight shards. Use the revisions above for comparable inputs. These variables override model downloads. GovReport still needs its pinned Parquet file in the Hub cache.

**Plan storage before a full run.** C3 writes about 67.5 GiB of BF16 Q/K/V traces. C1, C2 and C4 each write about 4.5 GiB. Reserve around 150 GiB of free space for a full run including models, the build environment and profiling output. Each active GovReport worker also keeps an 18 GiB host copy of the prefill cache. Budget at least 32 GiB of host RAM per worker plus system headroom. These are planning estimates.

## Experiment commands

The driver prints each subprocess command and stops on errors. Run one section at a time or use the combined command. The individual sections are independent. Repeating them before `all` duplicates work.

### Full experiment sequence

```bash
source .venv/bin/activate
python reproduce.py --help
nsys --version
python reproduce.py all --profile --two-gpus --output runs/paper
```

This runs `verify`, `table1`, `diagnostics`, `c1`, `c2`, `c3`, `c4` and `govreport` in order. It writes fresh Tables 1–3 and Figures 2, 4 and 5. Use `figures` for the two explanatory drawings and the archived plots. `memcheck` is separate.

- For **one GPU**, omit `--two-gpus`. All stages other than the full GovReport sweep use the first visible device.
- For **CUDA event timing without Nsight Systems**, omit `--profile` and the `nsys --version` check. Warm-core speedups and profiler resource columns remain empty. Figure 4 needs the warm-core data.
- To run without either optional feature, use `python reproduce.py all`. Each run has its own output root. All paths below are relative to that root.

### Table 1 — Synthetic attention

```bash
python reproduce.py table1 --profile
```

[benchmark.py](scripts/benchmark.py) generates seeded BF16 tensors and a permuted page map with 64 query heads, 4 KV heads, dimension 128 and page size 1. Decode uses batch 128, query length 1 and KV length 16,384. Causal prefill uses batch 1 and 65,536 tokens. The driver calibrates whole-tile skipping to approximately 50%, checks zero-skip parity and checks that counting preserves the output.

`table1/kernel.json` contains the cold-L2 results from 10 warmups and 50 timed iterations. The table reports the ratio of median native FA2 time to median BLASST time. With `--profile`, separate warm replays produce `table1/profile.json`, SQLite exports and Nsight reports. The resource columns show registers and local memory per thread from these launches. This local memory field reports bytes allocated per thread. It cannot determine the number of executed spill instructions.

New runs share one patched FA2 header across all stages. The original Table 1 snapshot predates the candidate-collection extension. The BLASST variant omits that extension at compile time. The archived measurements retain the original build's timings.

### Figure 2 — Dense diagnostics

```bash
python reproduce.py diagnostics
```

[diagnostics.py](scripts/diagnostics.py) reimplements the recorded diagnostic protocol. It reads GovReport test rows `789, 667, 821, 21, 337, 311, 253, 508`, takes 8,192 raw tokens per document without a chat template, and processes 100 greedy continuation tokens. The model uses BF16 dense SDPA. The observer computes FP32 scaled query-key scores at the selected positions.

- At position 8,292 it fits each layer's closest attainable 50% threshold. Running maxima reset every 4,096 keys. The global comparison uses all causal keys. Tile decisions cover 128 keys and combine the four query heads sharing a KV head.
- Around 2K, 4K, 6K and 8K, ten positions per window contribute to retention at offsets 1, 2, 4 and 8. Each head selects its top 1% of causal keys, rounding up and preferring the earlier position on ties. Retention is the fraction of the current cross-head union present in the future union.

The two CSVs under `diagnostics/` contain 36 layer rows and 160 position-offset rows. They drive `figures/fig2_diagnostics.pdf`. The original dense trace collection program and raw score tensors are outside this release. The offline path uses their exported CSVs.

### Table 2 and Figure 4 — Qwen3-8B

```bash
python reproduce.py qwen8b --profile
```

This runs all four cases. For an individual case, choose the corresponding command below. Add `--profile` to C1, C2 or C4 to measure warm attention kernels.

| Case | Standalone command | Protocol and main files |
| --- | --- | --- |
| C1 | `python reproduce.py c1` | Generate branch Q/K/V, then replay under matched thread-block counts. BLASST targets 75% skipping and Fronting targets 85%. See `c1/kernel.json`. |
| C2 | `python reproduce.py c2` | Calibrate on the forced input with 75% and 80% targets. See `c2/model.json` and `c2/kernel.json`. |
| C3 | `python reproduce.py c3` | Capture ten GSM8K traces per phase, jointly fit per-layer decode thresholds, and verify frozen forward passes. See `c3/calibration.json` and `c3/verification.json`. |
| C4 | `python reproduce.py c4 --profile` | Set Fronting's second-step threshold to the BLASST threshold divided by five. See `c4/thresholds.json`, `c4/model.json`, `c4/kernel.json`, `c4/profile.json` and `figures/fig4_qwen8b_per_layer.pdf`. |

C1, C2 and C4 share the first 16,384 Shakespeare tokens as input and force the next two tokens. Each method starts from a copy of the common sparse prefill cache. Only the second decode step enters the comparison. The original C1 tensor files are large and excluded. Its model pass regenerates the 16-split branch traces. Only the subsequent matched replay contributes to the C1 table row.

C3 pools skipped and eligible counts across all ten prompts for each layer and phase. The [bootstrap parameters](configs/bootstrap.json) and shared prefill thresholds came from Shakespeare. Shakespeare is excluded from the ten-prompt decode fit, but it contributed to initialization. Running `c4` alone uses the [bundled C3 calibration](configs/calibration10_gsm8k16k.json). Running `qwen8b` or `all` passes that run's new C3 calibration directly to C4.

**Reading the timings**

| Measure | Included work |
| --- | --- |
| Warm core | Nsight Systems median of 20 core launches per layer. The parser checks matching CTA counts and 128 threads per block. |
| Cold attention | FlashInfer CUDA event timing, median of 50 per layer, including split merge. A separate path includes candidate reordering. |
| Full step | CUDA events around the model's second decode, five warmups and 20 measurements. Cache preparation and calibration are outside timing. |
| Logits error | Relative L2 against dense decode. C2 uses the fixed 4,096 split. C4 uses native-planner logits as the fidelity reference and a fixed 4,096 split for dense timing. |

Attention speedup divides the sum of BLASST per-layer medians by the corresponding Fronting sum. Skip rate divides skipped owned tiles by eligible owned tiles. Repeated prefix reads contribute to timing and are excluded from the skip denominator. Top-1 agreement here concerns a forced prediction. Use GovReport to examine free generation.

### Table 3 and Figure 5 — Qwen3-4B GovReport

Choose one command. The full sweep includes both pilots and fits its own thresholds.

```bash
python reproduce.py pilot                  # Both eight-report operating points
python reproduce.py govreport              # Pilots and full sweep on one GPU
python reproduce.py govreport --two-gpus   # Pilots and paired two-GPU sweep
```

1. [Input preparation](scripts/govreport.py) reads 973 test rows in source order. It applies the non-thinking Qwen chat template and selects 8,192–15,360 input tokens with at least 512 reference tokens. There are 358 eligible reports in 45 batches of eight. The last two slots repeat the last report to fill the batch and are excluded from scoring.
2. [The pilots](scripts/govreport4b_batch8.py) use the first eight reports. They fit BLASST on dense decode queries at 75% and 50% target skipping. Fronting uses the fitted threshold divided by five and four, respectively. A separate [replay](scripts/pruning_replay.py) verifies the second pilot's generated token IDs and counts skips on active and padded rows after timing.
3. [Full workers](scripts/govreport4b_full_worker.py) reuse `govreport/pilot50/thresholds.json` across all 45 batches. The full score includes the first eight reports. The held-out score covers the remaining 350. Each worker runs one method on one batch in a fresh process.
4. In two-GPU mode, BLASST uses visible slot 0 and Fronting uses slot 1. Each card then runs its own dense comparison. In one-GPU mode, BLASST, Fronting and the common dense comparison run sequentially on slot 0.

All arms use the same 1,024-token chunked BLASST prefill with transferred prefill thresholds. **Dense** refers to dense decode. The KV capacity is 16,384. Generation is greedy for up to 1,024 new tokens, including the first token obtained from prefill. Finished rows remain in the physical batch with PAD tokens. ROUGE-L is the mean stemmed F1 multiplied by 100.

Mean step latency equals total decode seconds divided by total batched steps, converted to milliseconds. Methods can generate different numbers of tokens. Compare total prefill plus decode time separately. Model loading, cache copying, calibration and the counting replay are outside that total. The right panel of Figure 5 uses the **eight-report replay**. The latency panel uses all 45 batches.

## Outputs and troubleshooting

`summary.json` identifies the source as `measured` or `reference`. `tables.md` contains only the stages selected for that run. Unmeasured values appear as dashes. The raw stage files, plots and worker logs stay in the run directory. Keep runs under `runs/` so Git ignores large outputs and generated text. The standalone pilot writes under `pilot/`. The combined pilot and full sweep write under `govreport/`.

| Symptom | Check |
| --- | --- |
| pip reports a missing certificate issuer | Use a trusted CA bundle for this shell. On macOS with the system CA bundle at `/etc/ssl/cert.pem`, run `export PIP_CERT=/etc/ssl/cert.pem` before the install step. |
| FlashInfer reports an unsupported compiler or architecture | Check `CUDA_HOME`, `which nvcc` and `nvcc --version` in the allocated shell. Activate the environment used for setup. |
| First compilation runs out of host memory | Use `export MAX_JOBS=1` before the next invocation to limit parallel compilation. The default is four jobs. |
| Requested two GPUs but only one is visible | Check the Slurm allocation. Choose a one-GPU command if that is the intended comparison. |
| A Hub file is missing offline | Verify the revision, cache location and snapshot contents. Populate the cache on a connected machine before enabling `HF_HUB_OFFLINE`. |
| A run stops in a full benchmark worker | Open `govreport/<stream>/batch_<id>/worker.log`. A nonzero exit or missing completion file stops the sweep. |
| Warm columns are empty | Check `nsys --version` and run the relevant stage with `--profile`. The profiler must support CUDA and NVTX capture plus SQLite export. |
| Output directory exists | Pick another `--output` or omit it. Run directories are never overwritten. |

## Source map and credits

| Path | Role |
| --- | --- |
| [fronting/our_method.py](fronting/our_method.py) and [fronting/our_triton.py](fronting/our_triton.py) | Candidate collection, stable logical reordering, shared-prefix split decode and merge |
| [fronting/batch_decode.py](fronting/batch_decode.py) | Ragged batch cache append, split metadata, batched decode and fronting |
| [fronting/blasst_fa2.py](fronting/blasst_fa2.py) and [kernels/](kernels/) | Native and BLASST wrappers, CUDA helpers and the FlashInfer integration diff |
| [scripts/](scripts/) and [tests/](tests/) | Model drivers, calibration, profiling, aggregation, plots and correctness checks |
| [configs/](configs/), [data/](data/) and [reference/](reference/) | Revisions, plans, thresholds, small input files and archived plot data |

The baseline implements [BLASST](https://arxiv.org/abs/2512.12087) on [FlashInfer](https://github.com/flashinfer-ai/flashinfer). See the upstream [Apache 2.0 license](licenses/FlashInfer-LICENSE) and [notice](licenses/FlashInfer-NOTICE). Model and dataset terms are available on the source pages linked above. The repository excludes model weights, raw trace tensors, generated summaries, external source checkouts and profiler databases.
