"""The classes the package defines, every module imported: what a test that holds for every class of a kind walks, so
a new class cannot slip past it."""
from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys

import epistemetry


def package_classes() -> set[type]:
    """Every class defined in a module of the package, every module imported."""
    for m in pkgutil.walk_packages(epistemetry.__path__, "epistemetry."):
        importlib.import_module(m.name)
    return {c for name, module in list(sys.modules.items()) if name == "epistemetry" or name.startswith("epistemetry.")
            for _, c in inspect.getmembers(module, inspect.isclass) if c.__module__ == name}
