"""Compatibility namespace for pre-v0.7 imports.

The canonical package is :mod:`vld64`. This thin adapter preserves older
scripts and workflow invocations while callers migrate to the versioned name.
It is intentionally excluded from the measured 64 KiB :mod:`vld64` core.
"""
from vld64 import *
from vld64 import __all__, __version__
