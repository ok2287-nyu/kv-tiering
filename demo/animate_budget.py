"""Animation: how SnapKV-style eviction and tiered compression spend a growing budget.

    python demo/animate_budget.py --seed 3 --length 4096          # GIF in demo/out/
    python demo/animate_budget.py --seed 3 --length 4096 --no-answers   # skip generation (faster)

One prefill of the same document as the live demo (same seed, length, depth),
then both methods are planned at budgets from 3% to 50% of the full cache.
Each frame shows, for each method:

  * left: the share of cache entries (layer x KV head) that still hold each
    stretch of the document, in 16-token bins. This is coverage, not mean bits,
    so a token kept at 16 bits in a few heads does not look like a token kept
    at 2 bits in most heads;
  * right: how the cache entries are split between 16-bit, 4-bit, 2-bit and
    evicted;
  * the share of heads that hold the hidden fact, and (unless --no-answers)
    whether the method answers correctly at that budget.

Both methods use the same importance scores, so the only difference is the
allocation: eviction keeps fewer tokens at full precision, tiered keeps more
tokens at lower precision.

Note on the "fast-forward" reading: the tiered allocator picks how many tokens
each head keeps (a grid search), then upgrades kept tokens 2->4->16 bits in
order of error removed per byte. A larger budget mostly extends a smaller
one's plan, but the kept count can change between budgets, so frames are
separate plans, not literally steps of one greedy run.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

import run_demo as rd  # noqa: E402
from kvtier.cache import cache_len, clone_cache, greedy_generate, prefill_split  # noqa: E402
from kvtier.importance import record_attention  # noqa: E402
from kvtier.memory import plan_bytes  # noqa: E402
from kvtier.model import ModelDims  # noqa: E402
from kvtier.needle import build_prompt, expand_methods, make_needle, make_plan, needle_stats  # noqa: E402
from kvtier.tiers import QuantConfig, apply_plan  # noqa: E402

BUDGETS = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20,
           0.23, 0.26, 0.30, 0.35, 0.40, 0.45, 0.50]
METHODS = ["window_evict", "tiered"]
TIER_COLORS = {16: "#0e3d7e", 4: "#338ced", 2: "#9dc8f7", 0: "#eeeeee"}
TIER_NAMES = {16: "16-bit", 4: "4-bit", 2: "2-bit", 0: "evicted"}


@torch.no_grad()
def compute_frames(model, tok, hay, length, depth, seed, budgets, answers=True, window=64, bin_size=16):
    """One prefill, then each method planned (and optionally answered) at every budget."""
    rng = random.Random(f"demo-{seed}")  # same document and fact as run_demo.py
    needle = make_needle(rng)
    prompt = build_prompt(tok, hay, length, depth, needle, rng)
    dims = ModelDims.from_config(model.config)
    qcfg = QuantConfig()
    ids = prompt.ids.to(model.device)
    with record_attention(model, window=window) as rec:
        sp = prefill_split(model, ids)
    scores = rec.result()
    T = cache_len(sp.cache)
    eos = rd.eos_ids(model, tok)
    n_bins = (T + bin_size - 1) // bin_size

    frames = []
    for b in budgets:
        frame = {"budget": b, "methods": []}
        for spec in expand_methods([{"name": m} for m in METHODS], [b]):
            try:
                plan, _ = make_plan(spec, dims, T, scores, window, qcfg)
            except ValueError:  # budget below the protected tokens
                frame = None
                break
            kb = plan.key_bits
            cov = (kb > 0).float().mean(dim=(0, 1))  # [T]
            pad = torch.zeros(n_bins * bin_size)
            pad[:T] = cov
            cnt = torch.zeros(n_bins * bin_size)
            cnt[:T] = 1
            binned = (pad.view(n_bins, bin_size).sum(1) / cnt.view(n_bins, bin_size).sum(1)).numpy() * 100
            m = {
                "name": spec.name,
                "coverage_bins": binned,
                "tiers": {t: float((kb == t).float().mean()) for t in (16, 4, 2, 0)},
                "fact_kept": needle_stats(plan, prompt.needle_span)["needle_kept_frac"],
                "ratio": plan_bytes(plan, dims.head_dim, qcfg).ratio,
                "correct": None,
            }
            if answers:
                cache = apply_plan(clone_cache(sp.cache), plan, qcfg)
                out = greedy_generate(model, cache, sp.last_token, sp.last_position, 16, eos)
                del cache
                m["answer"] = tok.decode(out, skip_special_tokens=True).strip()
                m["correct"] = prompt.needle.value in m["answer"]
            frame["methods"].append(m)
        if frame is not None:
            frames.append(frame)
            if answers:
                print(f"  {b:>4.0%}  " + "   ".join(
                    f"{rd.LABELS[m['name']]}: {'CORRECT' if m['correct'] else 'wrong'}" for m in frame["methods"]), flush=True)
    return prompt, T, bin_size, frames


def render(prompt, T, bin_size, frames, path: Path, hold_at: float = 0.10, fps: int = 3):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    cmap = LinearSegmentedColormap.from_list("cov", rd.SEQ)
    s0, s1 = prompt.needle_span
    q = prompt.query_start if prompt.query_start is not None else T

    fig = plt.figure(figsize=(12, 4.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[30, 0.6, 2.2, 9], hspace=0.45, wspace=0.05,
                          left=0.20, right=0.97, top=0.76, bottom=0.16)
    strip_axes = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    cax = fig.add_subplot(gs[:, 1])
    bar_axes = [fig.add_subplot(gs[i, 3]) for i in range(2)]

    def draw(frame):
        for t in list(fig.texts):
            t.remove()
        fig.text(0.02, 0.93, f"Memory budget: {frame['budget']:.0%} of the full KV cache", fontsize=14,
                 color=rd.INK, weight="bold", va="center")
        fig.text(0.02, 0.865, "Same importance scores, same budget. Strips: share of cache entries (layer × head) "
                 "that still hold each stretch of the document, at any precision.", fontsize=8.5, color=rd.INK2,
                 va="center")
        im = None
        for ax, m in zip(strip_axes, frame["methods"]):
            ax.clear()
            im = ax.imshow(m["coverage_bins"][None, :], aspect="auto", cmap=cmap, vmin=0, vmax=100,
                           interpolation="nearest", extent=(0, len(m["coverage_bins"]) * bin_size, 0, 1))
            ax.add_patch(Rectangle((s0 - bin_size, 0), (s1 - s0) + 2 * bin_size, 1, fill=False,
                                   edgecolor="#f47230", lw=1.6))
            # Method name and its numbers in the left margin, so nothing collides with the markers.
            ax.text(-0.02, 0.62, rd.LABELS[m["name"]], transform=ax.transAxes, ha="right", va="center",
                    fontsize=10.5, color=rd.INK, weight="bold")
            line2 = f"fact held in {m['fact_kept']:.0%} of heads"
            ax.text(-0.02, 0.36, line2, transform=ax.transAxes, ha="right", va="center", fontsize=8.5,
                    color=rd.INK2)
            if m["correct"] is not None:
                ax.text(-0.02, 0.12, "✓ correct" if m["correct"] else "✗ wrong", transform=ax.transAxes,
                        ha="right", va="center", fontsize=9.5, weight="bold",
                        color="#1a7f37" if m["correct"] else "#c62828")
            ax.set_yticks([])
            ax.set_xlim(0, T)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(length=0, labelsize=8, colors=rd.INK2)
        strip_axes[0].set_xticklabels([])
        strip_axes[1].set_xlabel("token position in the prompt", fontsize=8.5, color=rd.INK2)
        for x, label in ((s0 + (s1 - s0) / 2, "hidden fact"), (min(q, T - 1), "question")):
            strip_axes[0].annotate(label, (x, 1), xytext=(0, 4), textcoords="offset points", ha="center",
                                   va="bottom", fontsize=8, color=rd.INK, annotation_clip=False)
        cax.clear()
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks([0, 25, 50, 75, 100])
        cb.set_label("% of entries kept", fontsize=8, color=rd.INK2)
        cb.outline.set_visible(False)
        cax.tick_params(labelsize=7, colors=rd.INK2)

        for i, (ax, m) in enumerate(zip(bar_axes, frame["methods"])):
            ax.clear()
            left = 0.0
            for t in (16, 4, 2, 0):
                v = m["tiers"][t] * 100
                ax.barh([0], [v], left=left, color=TIER_COLORS[t], height=0.7, label=TIER_NAMES[t],
                        edgecolor="white", linewidth=1.5)
                left += v
            kept = 100 - m["tiers"][0] * 100
            ax.text(min(kept, 70) + 2, 0, f"{kept:.0f}% kept", va="center", ha="left", fontsize=8.5, color=rd.INK)
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.6, 0.6)
            ax.set_yticks([])
            ax.set_xticks([0, 50, 100], ["0", "50", "100%"] if i == 1 else ["", "", ""])
            ax.tick_params(length=0, labelsize=8, colors=rd.INK2)
            for sp in ax.spines.values():
                sp.set_visible(False)
        bar_axes[0].set_title("How the cache entries are stored", fontsize=9.5, color=rd.INK, loc="left")
        bar_axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=4, fontsize=7.5, frameon=False,
                           handlelength=1.0, columnspacing=0.8)

    sequence = []
    for f in frames:
        n = 1
        if abs(f["budget"] - hold_at) < 1e-9:
            n = 3 * fps  # pause on the demo budget
        sequence += [f] * n
    sequence += [frames[-1]] * (2 * fps)  # hold the last frame

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, str(path), dpi=110):
        for f in sequence:
            draw(f)
            writer.grab_frame(facecolor=rd.SURFACE)
    # Also a still of the demo budget, for the slide.
    still = next((f for f in frames if abs(f["budget"] - hold_at) < 1e-9), frames[-1])
    draw(still)
    png = path.with_suffix(".png")
    fig.savefig(png, dpi=170, facecolor=rd.SURFACE)
    plt.close(fig)
    return png


def main(argv=None, model=None, tok=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    ap.add_argument("--no-answers", action="store_true", help="skip generation (no correct/wrong labels)")
    ap.add_argument("--haystack", help="text file for the document (default demo/haystack.txt), or 'synthetic'")
    ap.add_argument("--fps", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "demo" / "out"))
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args(argv)

    if model is None:
        from kvtier.model import load_model

        print("Loading Qwen2.5-1.5B-Instruct ...", flush=True)
        model, tok = load_model()
    hay = rd.load_hay(tok, args.haystack)
    print(f"Planning {len(args.budgets)} budgets" + ("" if args.no_answers else " and generating answers") + " ...",
          flush=True)
    prompt, T, bin_size, frames = compute_frames(model, tok, hay, args.length, args.depth, args.seed,
                                                 sorted(args.budgets), answers=not args.no_answers)
    if not frames:
        raise SystemExit("every budget was below the protected tokens; use larger --budgets")
    gif = Path(args.out) / f"budget_sweep_L{args.length}_s{args.seed}.gif"
    png = render(prompt, T, bin_size, frames, gif, fps=args.fps)
    print(f"\nAnimation: {gif}\nStill (10% budget): {png}")
    if not args.no_open:
        rd.open_file(gif)
    return frames


if __name__ == "__main__":
    main()
