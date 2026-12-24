"""Versioned canonical namespace and legacy compatibility contract tests."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys

import vld
import vld64


def test_distribution_version_and_api_contract_are_explicit() -> None:
    assert importlib.metadata.version("virtual-layer-dynamics-64") == vld64.__version__
    assert vld64.API_CONTRACT_VERSION == "vld64.api.v1"
    assert vld.API_CONTRACT_VERSION == vld64.API_CONTRACT_VERSION


def test_legacy_namespace_is_an_exact_root_api_adapter() -> None:
    assert vld.__version__ == vld64.__version__
    assert vld.__all__ == vld64.__all__
    for name in vld64.__all__:
        assert hasattr(vld64, name), name
        assert getattr(vld, name) is getattr(vld64, name), name


def test_canonical_and_legacy_module_entrypoints_are_available() -> None:
    for module in ("vld", "vld64"):
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()
