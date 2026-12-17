"""Regression: modal's local_entrypoint CLI lowercases parameter names, so any
uppercase letter in a main() parameter (e.g. size_cap_R) arrives lowercased and
TypeErrors at invocation (W15b post-merge failure). Keep all entrypoint params
lowercase."""

import inspect
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "modal_app"))


def test_modal_entrypoint_params_all_lowercase():
    pytest.importorskip(
        "modal", reason="modal only installed in the local/dev env, not CI test env"
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "modal_app_entry", REPO_ROOT / "modal_app" / "app.py"
    )
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass
    mains = [v for k, v in vars(mod).items() if k == "main" and callable(v)]
    assert mains, "no main() found in modal_app/app.py"
    for p in inspect.signature(mains[0]).parameters.values():
        assert p.name == p.name.lower(), (
            f"entrypoint param {p.name!r} has uppercase; modal CLI passes it lowercased "
            "and main() will TypeError (W15b size_cap_R bug)"
        )
        assert not re.search(r"[^a-z0-9_]", p.name), p.name
