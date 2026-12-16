"""Compatibility import forwarding to the installed canonical package."""
import importlib
import sys
_impl = importlib.import_module("pertrank_decisions.panel_adapter")
sys.modules[__name__] = _impl
