import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("jax")  # qang.qgeom requiere JAX; CI corre jobs sin JAX


def test_verify_cap84():
    path = Path(__file__).resolve().parents[1] / "tools" / "verify_cap84.py"
    spec = importlib.util.spec_from_file_location("verify_cap84", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.main() is None
