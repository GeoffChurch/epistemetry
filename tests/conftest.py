"""Turn on runtime shape checking when the optional `shapecheck` extra is installed.

The package's jaxtyping annotations are inert on their own -- they are only enforced by
an import hook, and the hook has to be installed BEFORE the package is imported, which is why this
lives in conftest.py rather than in a test. pytest imports conftest first, so annotating a module
and adding it to `SHAPE_CHECKED` below is all it takes to bring it under enforcement.

Absent the extra the suite runs exactly as before and `test_shapecheck.py` SKIPS rather than
passing vacuously -- the distinction matters, because an unenforced annotation is indistinguishable
from an enforced one at a glance.
"""
from __future__ import annotations

SHAPE_CHECKED = (
    "epistemetry.panel.redundancy",
    "epistemetry.ratings.pairwise",
    "epistemetry.ratings.selection",
    "epistemetry.stats.priors",
    "epistemetry.stats.checks",
)

try:
    from jaxtyping import install_import_hook
except ImportError:
    SHAPE_CHECKING_ACTIVE = False
else:
    for _module in SHAPE_CHECKED:
        install_import_hook(_module, "beartype.beartype").__enter__()
    SHAPE_CHECKING_ACTIVE = True
