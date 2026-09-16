"""Dependency-hygiene guard for the `kernelcore` core: it is numpy-only, so it can be consumed
(by `consumer`, `consumer`, ...) without pulling in torch/transformers/embedders/run machinery
(a consumer's docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo). This is
the STANDING GUARD that later Phase-1 tasks are gated against as they relocate the QC modules into
`kernelcore/*.py` -- it walks the whole package directory and parses imports with `ast` (no
hardcoded file list), so it keeps working unmodified as files are added."""
import ast
from pathlib import Path

# This package lives at <repo-root>/kernelcore/ (kernelcore is its own repo now); the test dir is a
# sibling. No project-root/package name collision can arise here (the package dir has __init__.py),
# so plain `pip install -e .` resolves the real package -- no compat flag needed.
KERNELCORE_PKG_DIR = Path(__file__).resolve().parent.parent / "kernelcore"

# Heavy/IO deps the core must never import. `consumer.*` is split: only these four submodules
# (the run machinery / embedders / translators / retrieval index) are banned -- a lightweight
# `consumer.something_else` utility is fine (nothing bans bare `consumer` either).
DENYLIST = (
    "torch",
    "transformers",
    "sentence_transformers",
    "fasttext",
    "consumer.workers",
    "consumer.index",
    "consumer.embedders",
    "consumer.translators",
)


def _is_denied(module_name: str) -> bool:
    """`module_name` matches a denylist entry exactly, or the entry is a dotted prefix of it
    (`torch.nn` counts as `torch`; `consumer.workers.foo` counts as `consumer.workers`)."""
    return any(module_name == denied or module_name.startswith(denied + ".") for denied in DENYLIST)


def _imported_names(py_file: Path) -> set[str]:
    """Every dotted module name this file imports, covering both `import X` and `from X import Y`
    (the latter contributes both the bare `X` and the combined `X.Y`, so `from consumer import
    workers` is caught the same as `import consumer.workers`). Purely static (ast-parsed, not
    executed) so it can scan files that pull in dependencies not installed in this environment."""
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_kernelcore_importable():
    import kernelcore

    # Guard that the real package loaded (not an empty namespace-package shadow): __file__ must point
    # at this repo's kernelcore/__init__.py. Belt-and-suspenders -- in the standalone repo the old
    # <root>/kernelcore/ wrapper-name collision cannot occur, but the assert stays cheap insurance.
    assert kernelcore.__file__ is not None, (
        "`kernelcore` resolved to a namespace package (no __init__.py), not the real "
        "kernelcore/__init__.py -- reinstall with `pip install -e .`"
    )
    assert Path(kernelcore.__file__).resolve() == KERNELCORE_PKG_DIR / "__init__.py"


def test_core_imports_no_heavy_deps():
    assert KERNELCORE_PKG_DIR.is_dir(), f"expected package dir at {KERNELCORE_PKG_DIR}"
    violations = [
        f"{py_file.relative_to(KERNELCORE_PKG_DIR)}: {name}"
        for py_file in sorted(KERNELCORE_PKG_DIR.rglob("*.py"))
        for name in _imported_names(py_file)
        if _is_denied(name)
    ]
    assert not violations, f"heavy/forbidden imports found under {KERNELCORE_PKG_DIR}: {violations}"
