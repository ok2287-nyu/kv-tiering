"""Demo smoke test: the live demo runs end to end and draws its tier map
(tiny model, character tokenizer, synthetic document)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_runs_and_plots(model, tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "demo"))
    sys.path.insert(0, str(ROOT / "tests"))
    import run_demo
    from test_needle_harness import CharTokenizer

    tok = CharTokenizer(model.config.vocab_size)
    rows = run_demo.main(
        ["--length", "600", "--budget", "0.3", "--haystack", "synthetic", "--out", str(tmp_path), "--no-open"],
        model=model, tok=tok,
    )
    assert [r["method"] for r in rows] == ["full", "streaming", "window_evict", "tiered"]
    assert all(r["ratio"] <= 0.3 + 1e-9 for r in rows[1:])
    pngs = list(tmp_path.glob("tiers_*.png"))
    assert len(pngs) == 1 and pngs[0].stat().st_size > 10_000
    out = capsys.readouterr().out
    assert "hidden fact" in out and "tiered (ours)" in out


def test_demo_scan(model, tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "demo"))
    import run_demo
    from test_needle_harness import CharTokenizer

    tok = CharTokenizer(model.config.vocab_size)
    run_demo.main(["--length", "500", "--budget", "0.3", "--haystack", "synthetic", "--scan", "2", "--out", str(tmp_path)],
                  model=model, tok=tok)
    assert "Pick a seed" in capsys.readouterr().out
