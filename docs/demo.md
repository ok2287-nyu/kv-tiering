# Demo: setup and run

The demo runs one document through four compression methods at the same
memory budget, prints each method's answer, and draws a tier map: the
precision each method kept every token at, with a zoom on the hidden fact.

## Laptop setup (Windows, NVIDIA GPU) — do this before presentation day

Needs ~4 GB free GPU memory at 8k tokens (Qwen2.5-1.5B weights ≈ 3 GB).

1. Install **Python 3.11** (python.org; tick "Add python.exe to PATH") and **Git**.
   Check the NVIDIA driver: `nvidia-smi` should list your GPU.
2. In PowerShell:
   ```powershell
   git clone https://github.com/ok2287-nyu/kv-tiering.git
   cd kv-tiering
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   # CUDA build of torch FIRST: PyPI's default torch on Windows is CPU-only
   pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   pip install -e .
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   The last line must print `True` and your GPU's name.
3. Download the model and the document text once:
   ```powershell
   python demo/prepare.py
   ```

## Rehearsal

```powershell
python demo/run_demo.py --scan 8          # 8 random facts: who answers correctly at 10% memory
python demo/run_demo.py --seed 3          # the live run with a seed you picked
# same thing via the package entry point: python -m kvtier.demo --seed 3
```

`--scan` lists, for each seed, which methods got it right. Pick a seed that
shows the typical pattern. **In the talk, say it is one example; the
aggregate numbers are on the slides** (at 10% memory over 135 prompts:
tiered 82%, SnapKV-style 20%, StreamingLLM 3%).

Other knobs: `--length 4096`, `--depth 0.3`, `--budget 0.2`, `--methods full streaming h2o window_evict tiered`.

## On the day

- Set `$env:HF_HUB_OFFLINE = "1"` so nothing touches the network.
- Run once before your slot (first CUDA call is slow); then the live run is a few seconds.
- If the laptop fails: run the same commands in an OOD GPU session on Cloud
  Bursting (start it 10 min early — nodes take 5–10 min to boot, and idle
  GPU instances are shut down after 20 min), or play the recorded backup.
- Don't quote timings: none were measured, and quantization is simulated.

## What to say while it runs (≈ 2 min)

1. "8,000 tokens of Wikipedia; one sentence hides a 7-digit number; the question is at the end."
2. "Every method gets 10% of the cache's memory."
3. Read the table: StreamingLLM kept only the start and the end, so the fact is gone.
   SnapKV-style kept the top-scoring 10% of tokens at full precision and lost part of the number.
   Tiered kept far more tokens at 2–4 bits and the fact at higher precision.
4. Show the zoom: per-token bits on the digits for each method.
