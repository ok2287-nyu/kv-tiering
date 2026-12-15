"""Demo entry point inside the package.

    python -m kvtier.demo prepare                       # once: model + document text, offline afterwards
    python -m kvtier.demo --seed 3 --length 4096        # the live demo: four methods at 10% memory + tier map
    python -m kvtier.demo animate --seed 3 --length 4096  # budget-sweep animation (GIF)

The same commands also work as ``kvt-demo ...`` after ``pip install -e .``.
This module only dispatches to the scripts in ``demo/`` (``prepare.py``,
``run_demo.py``, ``animate_budget.py``); all the method code they run lives in
``kvtier``. It needs the repository checkout (an editable install), because
the demo scripts and their document text live outside the package.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO / "demo"
COMMANDS = {"prepare": "prepare", "animate": "animate_budget"}


def _load(name: str):
    """Import ``demo/<name>.py`` as a module."""
    path = DEMO_DIR / f"{name}.py"
    if not path.exists():
        raise SystemExit(
            f"{path} not found: run the demo from a clone of the repository "
            "(pip install -e . inside it), not from a plain package install."
        )
    if str(DEMO_DIR) not in sys.path:
        sys.path.insert(0, str(DEMO_DIR))  # animate_budget imports run_demo
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in COMMANDS:
        module = _load(COMMANDS[argv[0]])
        if argv[0] == "prepare":
            return module.main()
        return module.main(argv[1:])
    return _load("run_demo").main(argv)


if __name__ == "__main__":
    main()
