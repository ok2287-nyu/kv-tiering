"""Live demo: the same document, the same 10% memory budget, four ways to compress.

    python demo/run_demo.py                      # 8k-token document, needle at 50% depth, 10% memory
    python demo/run_demo.py --length 4096 --depth 0.3 --budget 0.2 --seed 3
    python demo/run_demo.py --scan 10            # try seeds 0-9 quickly and list outcomes

What it shows:
  1. a Wikipedia document with one hidden fact ("The special magic number
     for <city> is <7 digits>.") and a question about it at the end;
  2. each method's answer from its compressed cache, and the memory used;
  3. a tier map: for every token, the precision each method kept it at
     (averaged over layers and heads), with a zoom on the hidden fact.

Memory for the 4-bit and 2-bit tiers is *accounted* (quantization is
simulated); evicted tokens are physically removed. The demo makes no speed
claims, because none were measured.

Runs offline after ``python demo/prepare.py`` (model + haystack text cached).
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvtier.memory import full_bytes_per_token  # noqa: E402
from kvtier.model import ModelDims  # noqa: E402
from kvtier.needle import build_prompt, expand_methods, load_haystack_text, make_needle, needle_stats, run_trial  # noqa: E402

HAYSTACK_FILE = ROOT / "demo" / "haystack.txt"
LABELS = {
    "full": "full cache",
    "streaming": "StreamingLLM",
    "h2o": "H2O",
    "window_evict": "SnapKV-style eviction",
    "tiered": "tiered (ours)",
}
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
SEQ = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def eos_ids(model, tok) -> set[int]:
    ids = {tok.eos_token_id}
    g = getattr(model.generation_config, "eos_token_id", None)
    ids.update(g if isinstance(g, (list, tuple, set)) else [g])
    return {i for i in ids if i is not None}


def load_hay(tok, path: str | None):
    p = Path(path) if path else HAYSTACK_FILE
    if path == "synthetic":
        text = load_haystack_text("synthetic")
    elif p.exists():
        text = p.read_text(encoding="utf-8")
    else:
        print(f"(no {p}; loading WikiText-103 via datasets. Run demo/prepare.py to work offline)", flush=True)
        text = load_haystack_text("wikitext")
    return tok(text, add_special_tokens=False).input_ids


def run_once(model, tok, hay, length, depth, budget, seed, methods, window=64):
    rng = random.Random(f"demo-{seed}")
    needle = make_needle(rng)
    prompt = build_prompt(tok, hay, length, depth, needle, rng)
    specs = expand_methods([{"name": m} for m in methods], [budget])
    plans: list = []
    rows = run_trial(model, tok, prompt, specs, window=window, max_new_tokens=16,
                     eos_ids=eos_ids(model, tok), plans_out=plans)
    return prompt, rows, plans


def print_report(model, prompt, rows, plans, budget, out_png):
    dims = ModelDims.from_config(model.config)
    T = prompt.length - 1
    full_mb = full_bytes_per_token(dims) * T / 2**20
    s0, _ = prompt.needle_span
    print()
    print(f"Document : {prompt.length:,} tokens of Wikipedia, one hidden fact at {prompt.depth:.0%} depth (token {s0:,})")
    print(f"           \"{prompt.needle.text.strip()}\"")
    print(f"Question : {prompt.needle.question}")
    print(f"Budget   : {budget:.0%} of the full KV cache (full = {full_mb:,.0f} MB, budget = {full_mb * budget:,.1f} MB)")
    print()
    print(f"  {'method':<24}{'memory':>8}   {'answer':<16}{'result':<9}{'fact kept*':>10}")
    print(f"  {'-' * 24}{'-' * 8}   {'-' * 16}{'-' * 9}{'-' * 10}")
    for r, plan in zip(rows, plans):
        name = LABELS.get(r["method"], r["method"])
        ans = (r["answer"][:11] + "...") if len(r["answer"]) > 14 else r["answer"]
        kept = needle_stats(plan, prompt.needle_span)["needle_kept_frac"]
        result = "CORRECT" if r["correct"] else "wrong"
        print(f"  {name:<24}{r['ratio']:>7.1%}   {ans!s:<16}{result:<9}{kept:>10.0%}")
    print()
    print("  * share of (layer, head) cache entries that still hold the hidden fact's tokens")
    print("  Memory for 4/2-bit tiers is accounted (simulated quantization); evicted tokens are removed.")
    print(f"\nTier map: {out_png}")


def plot_tiers(tok, prompt, rows, plans, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("bits", SEQ)
    keep = [(r, p) for r, p in zip(rows, plans) if r["method"] != "full"]
    names = [f"{LABELS.get(r['method'], r['method'])}  ({'correct' if r['correct'] else 'wrong'})" for r, _ in keep]
    mean_bits = torch.stack([p.key_bits.float().mean(dim=(0, 1)) for _, p in keep]).numpy()  # [methods, T]
    T = mean_bits.shape[1]
    s0, s1 = prompt.needle_span
    lo, hi = max(0, s0 - 8), min(T, s1 + 8)

    fig = plt.figure(figsize=(12, 1.0 + 0.9 * len(keep) + 2.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[len(keep), len(keep) * 1.3], width_ratios=[40, 1], hspace=0.75, wspace=0.03)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    cax = fig.add_subplot(gs[0, 1])
    cax2 = fig.add_subplot(gs[1, 1])

    im = ax1.imshow(mean_bits, aspect="auto", cmap=cmap, vmin=0, vmax=16, interpolation="nearest")
    ax1.set_yticks(range(len(keep)), names, color=INK, fontsize=9)
    ax1.set_xlabel("token position in the prompt", color=INK2, fontsize=9)
    ax1.set_title("Precision each method kept, per token (mean over layers and heads)", loc="left", color=INK,
                  fontsize=10, pad=30)
    # Outline (not fill) the fact so the methods' tiers there stay visible.
    from matplotlib.patches import Rectangle

    ax1.add_patch(Rectangle((s0 - 0.5, -0.5), s1 - s0, len(keep), fill=False, edgecolor="#f47230", lw=1.6))
    q = prompt.query_start if prompt.query_start is not None else T
    for x, label in ((s0 + (s1 - s0) / 2, "hidden fact"), (min(q, T - 1), "question")):
        ax1.annotate(label, (x, -0.5), xytext=(0, 14), textcoords="offset points", ha="center", va="bottom",
                     color=INK, fontsize=8, annotation_clip=False,
                     arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))

    # The zoom shows COVERAGE, not mean bits: the share of (layer, head) cache
    # entries that still hold each token at any precision. A mean hides the
    # difference that decides the answer: 3 mean bits can be "evicted in 81% of
    # heads, 16-bit in 19%" (eviction) or "2-bit in most heads" (tiered).
    keep_pct = torch.stack([(p.key_bits > 0).float().mean(dim=(0, 1)) for _, p in keep]).numpy() * 100
    zoom = keep_pct[:, lo:hi]
    im2 = ax2.imshow(zoom, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    toks = [tok.decode([t]).replace("\n", "\\n") for t in prompt.ids[0, lo:hi].tolist()]
    ax2.set_xticks(range(hi - lo), toks, rotation=60, ha="right", fontsize=7, color=INK)
    ax2.set_yticks(range(len(keep)), [n.split("  (")[0] for n in names], color=INK, fontsize=9)
    ax2.set_title("Zoom on the hidden fact: % of cache entries (layer × head) that still hold each token, at any precision",
                  loc="left", color=INK, fontsize=10)
    for i in range(zoom.shape[0]):
        for j in range(zoom.shape[1]):
            v = zoom[i, j]
            ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color=SURFACE if v > 55 else INK)
    for j in range(s0 - lo, s1 - lo):
        ax2.get_xticklabels()[j].set_fontweight("bold")
    for ax in (ax1, ax2):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("mean bits per cache entry", color=INK2, fontsize=8)
    cb.set_ticks([0, 2, 4, 8, 16])
    cb.outline.set_visible(False)
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label("% of entries kept", color=INK2, fontsize=8)
    cb2.set_ticks([0, 25, 50, 75, 100])
    cb2.outline.set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def open_file(path: Path):
    """Open the image in the default viewer. Falls back to Explorer on Windows,
    and says how to open it by hand if nothing works (it may also open *behind*
    the terminal window)."""
    path = Path(path).resolve()
    try:
        if sys.platform.startswith("win"):
            try:
                os.startfile(str(path))  # noqa: S606 (Windows only)
            except OSError:
                subprocess.run(["explorer", str(path)], check=False)
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False, stderr=subprocess.DEVNULL)
        print("(opening the image; if it doesn't appear, check behind this window)")
    except OSError as e:
        print(f"(couldn't open the image automatically: {e})")
    if sys.platform.startswith("win"):
        print(f'To open it by hand:  ii "{path}"')


def main(argv=None, model=None, tok=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=int, default=8192, help="prompt length in tokens")
    ap.add_argument("--depth", type=float, default=0.5, help="where the fact sits (0 = start, 1 = end)")
    ap.add_argument("--budget", type=float, default=0.10, help="memory budget as a fraction of the full cache")
    ap.add_argument("--seed", type=int, default=0, help="which random fact/document passage")
    ap.add_argument("--methods", nargs="+", default=["full", "streaming", "window_evict", "tiered"])
    ap.add_argument("--haystack", help="text file for the document (default demo/haystack.txt), or 'synthetic'")
    ap.add_argument("--scan", type=int, help="run seeds 0..N-1 and list who answers correctly, then exit")
    ap.add_argument("--out", default=str(ROOT / "demo" / "out"))
    ap.add_argument("--no-open", action="store_true", help="don't open the tier map image")
    args = ap.parse_args(argv)

    if model is None:
        from kvtier.model import load_model

        print("Loading Qwen2.5-1.5B-Instruct ...", flush=True)
        model, tok = load_model()
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Model on {dev}", flush=True)
    hay = load_hay(tok, args.haystack)

    if args.scan:
        print(f"\nseed  " + "  ".join(f"{LABELS.get(m, m)[:14]:>14}" for m in args.methods))
        for seed in range(args.scan):
            _, rows, _ = run_once(model, tok, hay, args.length, args.depth, args.budget, seed, args.methods)
            print(f"{seed:>4}  " + "  ".join(f"{('CORRECT' if r['correct'] else 'wrong'):>14}" for r in rows), flush=True)
        print("\nPick a seed for the live run. Say in the talk that it is one example; the aggregate results are on the slides.")
        return None

    prompt, rows, plans = run_once(model, tok, hay, args.length, args.depth, args.budget, args.seed, args.methods)
    png = Path(args.out) / f"tiers_L{args.length}_d{args.depth:.2f}_b{args.budget:.2f}_s{args.seed}.png"
    plot_tiers(tok, prompt, rows, plans, png)
    print_report(model, prompt, rows, plans, args.budget, png)
    if not args.no_open:
        open_file(png)
    return rows


if __name__ == "__main__":
    main()
