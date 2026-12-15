# kv-tiering

Importance-aware mixed-precision KV-cache compression. Each cached token
gets a precision tier per KV head: full precision, 4-bit, 2-bit, or evicted.
Tiers are allocated from prompt attention under a fixed memory budget. The
method is compared against StreamingLLM, H2O and uniform quantization on
Qwen2.5-1.5B-Instruct.

NYU CSCI-GA 3033-091 (Fall 2026) final project.

**Report:** [`docs/report/main.pdf`](docs/report/main.pdf) (ACM format; LaTeX source alongside).

## Results

Qwen2.5-1.5B-Instruct, one A100. All methods are held to the same accounted
memory; *SnapKV-style* uses exactly the same importance scores as *tiered*, so
the gap between them is the allocation alone.

**Needle in a haystack** (135 prompts: 4k/8k/16k tokens × 9 depths × 5; question at the end):

| memory | tiered (ours) | SnapKV-style | StreamingLLM | H2O |
|---|---|---|---|---|
| 5% | **39%** | 5% | 0% | 0% |
| 10% | **82%** | 20% | 3% | 0% |
| 20% | **98%** | 53% | 15% | 5% |
| 30% | **100%** | 81% | 26% | 11% |
| 50% | **100%** | 96% | 54% | 22% |

Full cache 100%; uniform 4-bit (31.25% memory) 100%; uniform 2-bit (18.75%) 81%.
Tiered beats every eviction baseline at every budget (exact McNemar p < 1e-4;
vs SnapKV-style at 50%, p = 0.03) and *ties* uniform 2-bit with about half its
memory (p = 0.88).

**Plain-text continuation** (60 WikiText passages, ΔNLL vs full cache, nats/token, lower is better):
at 10% memory tiered +0.018, SnapKV-style +0.066, H2O +0.068, StreamingLLM
+0.076; uniform 2-bit at 18.75% +0.072.

**Where it fails:** if the document is compressed *before* the question is seen,
tiered at 10% drops from 85% to 13% while uniform 2-bit is unaffected (89%).
The method is query-aware: use it when the question is known at compression
time, uniform quantization otherwise.

Ablations, the per-token case study and the depth analysis are in the report.

**What is measured vs. accounted.** Quantization is *simulated*
(quantize → dequantize, tensors stay bf16), so its memory savings are
computed, not measured. Eviction physically removes tokens, so its savings are
real. No speed or latency claims are made.

## Demo

The demo's entry point is in the package, `src/kvtier/demo.py` (it runs the
scripts in `demo/`). From a clone with `pip install -e .`:

```bash
python -m kvtier.demo prepare                         # once: model + document text, so the demo runs offline
python -m kvtier.demo --scan 8                        # which methods answer correctly at 10% memory, per seed
python -m kvtier.demo --seed 3 --length 4096          # one run: answers side by side + tier map image
python -m kvtier.demo animate --seed 3 --length 4096  # budget-sweep animation (GIF)
```

`kvt-demo ...` is the same command, and `python demo/run_demo.py ...` still
works. Needs an NVIDIA GPU with about 6 GB (tested on an RTX 4050 laptop GPU).
Setup on a Windows laptop and what to say while it runs: `docs/demo.md`.

## Layout

```
src/kvtier/     cache access, quantizer, tier plans, memory accounting, demo entry point
tests/          verification tests (run before any reported result)
scripts/        HPC setup, Slurm jobs, smoke run
docs/           report (docs/report), architecture & design decisions, demo notes, TA feedback
experiments/    needle sweep + summary (bootstrap CIs), YAML configs
results/        sweep outputs (JSONL) and summaries
demo/           live demo (run_demo.py) and offline preparation (prepare.py)
```

## Quick start (any machine, CPU, ~1 min)

The tests default to a tiny randomly initialised Qwen2 model, so they need
no GPU and no download.

```bash
git clone https://github.com/ok2287-nyu/kv-tiering.git
cd kv-tiering
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q          # expect: 72 passed
```

## NYU HPC Cloud Bursting

Course work runs on Cloud Bursting (not Torch), via a terminal from
https://ood.burst.hpc.nyu.edu/ (NYU VPN off campus). Jobs use account
`csci_ga_3033_91-2026fa` and partition `c12m85-a100-1` (1× A100 40 GB);
the course allocation is 300 GPU hours. If the system Python is older than
3.10, `setup_hpc.sh` installs a standalone Python 3.11 on /scratch with `uv`.

```bash
# once
git clone https://github.com/ok2287-nyu/kv-tiering.git
cd kv-tiering
bash scripts/setup_hpc.sh        # venv on /scratch, pinned deps, model download

# each time
git pull
sbatch scripts/verify.sbatch     # tests on tiny model, tests on real model (fp32), smoke run (bf16)
tail -f logs/verify-<jobid>.out
```

Expected at the end of the log: two `passed` lines and `smoke OK`.

Needle-in-a-haystack sweep (rerun `setup_hpc.sh` once first: it now also
caches WikiText-103 for the haystack):

```bash
sbatch scripts/needle.sbatch experiments/configs/needle_quick.yaml   # ~10 trials, minutes
sbatch scripts/needle.sbatch experiments/configs/needle_main.yaml    # 135 trials
```

The log ends with the summary: accuracy per method × memory budget with
95% Wilson intervals, paired comparisons of tiered vs each baseline (paired
bootstrap CI of the difference, exact McNemar test), and accuracy by length
and depth. It's also written to `results/<name>.summary.md`; figures go to
`results/figures/` (rate–distortion curve, depth heatmaps). Raw rows, each
tagged with Slurm job id and git commit, go to `results/*.jsonl`.

Perplexity and ablations use the generic sweep script (same auto-resubmit,
results lock and resume):

```bash
sbatch scripts/sweep.sbatch perplexity experiments/configs/ppl_main.yaml        # 60 texts, no question at the end
sbatch scripts/sweep.sbatch needle     experiments/configs/needle_ablation.yaml # tiered variants + key-vs-value bits
```

Perplexity: each trial compresses the cache of a WikiText-103 prefix, then
scores the next 256 tokens through it (every token, including the first,
depends on the compressed cache). The summary reports ΔNLL vs the full cache,
paired per text. Ablation variants are tagged methods in the config
(`tag:`); the summary compares each with default tiered on the same prompts.

Figures for the report:

```bash
python experiments/plot_needle.py results/needle_main.jsonl   # rate–distortion curve + depth heatmaps
python demo/animate_budget.py --seed 3 --length 4096          # budget-sweep animation (laptop GPU is enough)
```

Build the report: `cd docs/report && latexmk -pdf main.tex` (acmart class included).

Analysis tools (no GPU needed unless noted):

```bash
python experiments/clean_results.py --config <cfg>          # audit: corrupt/self-contradictory rows, completeness
python experiments/compare_runs.py <a.jsonl> <b.jsonl>        # row-by-row agreement between two runs
python experiments/diagnose_scores.py --config <cfg> --lengths 8192 --depths 0.1 0.5 0.9   # GPU: why scores keep/lose the needle
```

Long sweeps resubmit themselves: 5 minutes before the 3-hour limit the job
stops the sweep, submits a continuation job (same config), and exits. The
continuation resumes from the results file. This happens at most 4 times
(`KVT_MAX_RESUBMITS`), and never after a crash. Follow the chain with
`squeue -u $USER` and the newest `logs/needle-*.out`.

Configuration lives in environment variables (see `.env.example`): `KVT_MODEL`,
`HF_HOME`, `KVT_REAL_MODEL`. No secrets are needed.

## Versions

`torch==2.9.1`, `transformers==5.23.0` (pinned). The cache API changes
between transformers releases, and `src/kvtier/cache.py` is written against
5.23 exactly. See `docs/architecture.md` for why positions are passed
explicitly after eviction.
