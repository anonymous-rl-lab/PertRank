"""Compatibility import forwarding to the installed canonical package."""
import importlib
import sys
_impl = importlib.import_module("pertrank_decisions.engine.fixed_target_engine")
if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
