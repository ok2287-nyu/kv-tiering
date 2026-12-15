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


def test_budget_animation(model, tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "demo"))
    sys.path.insert(0, str(ROOT / "tests"))
    import animate_budget
    from test_needle_harness import CharTokenizer

    tok = CharTokenizer(model.config.vocab_size)
    frames = animate_budget.main(
        ["--length", "600", "--budgets", "0.05", "0.1", "0.2", "0.3", "--haystack", "synthetic",
         "--out", str(tmp_path), "--no-open", "--fps", "1"],
        model=model, tok=tok,
    )
    # 0.05 is below the protected tokens at this length and is skipped
    assert [f["budget"] for f in frames] == [0.1, 0.2, 0.3] or [f["budget"] for f in frames] == [0.2, 0.3]
    for f in frames:
        for m in f["methods"]:
            assert abs(sum(m["tiers"].values()) - 1) < 1e-6
            assert m["ratio"] <= f["budget"] + 1e-9
            assert m["correct"] in (True, False)
    assert len(list(tmp_path.glob("*.gif"))) == 1 and len(list(tmp_path.glob("*.png"))) == 1


def test_package_entry_point_dispatches(monkeypatch):
    """python -m kvtier.demo forwards to the scripts in demo/."""
    from kvtier import demo as entry

    calls = []
    real_load = entry._load

    def fake_load(name):
        mod = real_load(name)  # the script must exist and import cleanly
        monkeypatch.setattr(mod, "main", lambda *a: calls.append((name, a)))
        return mod

    monkeypatch.setattr(entry, "_load", fake_load)
    entry.main(["--seed", "3", "--length", "4096"])
    entry.main(["animate", "--seed", "3"])
    entry.main(["prepare"])
    assert calls == [
        ("run_demo", (["--seed", "3", "--length", "4096"],)),
        ("animate_budget", (["--seed", "3"],)),
        ("prepare", ()),
    ]
