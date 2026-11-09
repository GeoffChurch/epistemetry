"""Runtime shape checking, on with `pytest --shapecheck` when the optional `shapecheck` extra is installed.

The package's jaxtyping annotations are inert on their own -- they are only enforced by
an import hook, and the hook has to be installed BEFORE the package is imported, which is why this
lives in conftest.py rather than in a test: `pytest_configure` runs before any test module is
collected, so annotating a module and adding it to `SHAPE_CHECKED` below is all it takes to bring it
under enforcement.

Off by default: beartype checks every call into a checked module, so the suite takes longer with the checks on (on
2 cores, 2m00s against 1m16s, 2026-11-07). Run `pytest --shapecheck` before a change to a checked module's shapes is
pushed.

The hook wraps every function definition, nested ones too, and a nested function is wrapped afresh each time its
enclosing function runs (beartype builds and compiles its checker then): in panel_fit that was 97,000 wrappers in one
test, more than half its time. So a checked module defines no function inside another; what one would close over it
takes as arguments, through `functools.partial` where it is handed on as a callable.

Without the option, or without the extra, `test_shapecheck.py` SKIPS rather than passing
vacuously -- the distinction matters, because an unenforced annotation is indistinguishable from an
enforced one at a glance.
"""
from __future__ import annotations

import pytest

SHAPE_CHECKED = (
    "epistemetry.models.declarations",
    "epistemetry.models.kernels",
    "epistemetry.models.lgm",
    "epistemetry.models.likelihoods",
    "epistemetry.models.panel_fit",
    "epistemetry.panel.first_order",
    "epistemetry.panel.redundancy",
    "epistemetry.ratings.pairwise",
    "epistemetry.ratings.selection",
    "epistemetry.ratings.lfo",
    "epistemetry.stats.priors",
    "epistemetry.stats.checks",
    "epistemetry.stats.psis",
    "epistemetry.stats.retention",
    "epistemetry.viz.forecast",
    "epistemetry.viz.cells",
    "epistemetry.viz.readings",
)

#: Why shape checking is off, or None when it is on; read by test_shapecheck.py's skip.
SHAPE_CHECKING_OFF: str | None = "shape checking is off: run pytest --shapecheck"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--shapecheck", action="store_true",
                     help="enforce the jaxtyping annotations of SHAPE_CHECKED at runtime (needs the shapecheck extra)")


def pytest_configure(config: pytest.Config) -> None:
    global SHAPE_CHECKING_OFF
    if not config.getoption("--shapecheck"):
        return
    try:
        from jaxtyping import install_import_hook
    except ImportError:
        SHAPE_CHECKING_OFF = "shape checking needs the optional extra: pip install -e '.[shapecheck]'"
        return
    for module in SHAPE_CHECKED:
        install_import_hook(module, "beartype.beartype").__enter__()
    SHAPE_CHECKING_OFF = None
