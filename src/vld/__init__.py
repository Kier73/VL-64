"""Compatibility namespace for pre-v0.7 imports.

The canonical package is :mod:`vld64`. This thin adapter preserves root-level
public exports and the legacy `python -m vld` entry point. It does not alias
private submodules such as `vld.micro_kernel`; new consumers must import
documented interfaces from :mod:`vld64`. The adapter is intentionally excluded
from the measured 64 KiB :mod:`vld64` core.
"""
from vld64 import *
from vld64 import __all__, __version__
