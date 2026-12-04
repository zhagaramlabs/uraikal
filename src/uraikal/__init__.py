"""Uraikal (உரைகல், "touchstone"): a Tamil benchmark, and the Tamil text tools it scores with."""
import importlib

__version__ = "0.3.0"
__all__ = ["__version__", "g2p", "phonetic", "tn"]

_SUBMODULES = {"g2p", "phonetic", "tn"}


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
