"""One-time preparation so the demo runs offline (do this before presentation day).

    python demo/prepare.py

1. downloads Qwen2.5-1.5B-Instruct into the Hugging Face cache (~3 GB);
2. writes demo/haystack.txt: about 300k characters of WikiText-103 (test
   split, CC BY-SA 3.0), cleaned the same way as the experiments;
3. checks that the GPU is visible to PyTorch.

After this, set HF_HUB_OFFLINE=1 for the demo if the room has bad Wi-Fi.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import torch
    from huggingface_hub import snapshot_download

    from kvtier.model import DEFAULT_MODEL
    from kvtier.needle import load_haystack_text

    print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " -- the demo will run on CPU, slowly"))
    print(f"downloading {DEFAULT_MODEL} ...", flush=True)
    print("model cached at", snapshot_download(DEFAULT_MODEL))
    print("loading WikiText-103 test split ...", flush=True)
    text = load_haystack_text("wikitext", n_chars=300_000)
    out = ROOT / "demo" / "haystack.txt"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text):,} characters)")
    print("\nReady. Try:  python demo/run_demo.py --scan 5")


if __name__ == "__main__":
    main()
