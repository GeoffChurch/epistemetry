"""The package is six parts, and only these import edges are allowed between them.

- `stats`: priors, the variance-share prior, model checks, a NUTS sampler and its diagnostics, where independent
  work runs (`stats.pools`), and the records
  every part keeps its configuration objects as (`stats.records`).
- `panel`: many disagreeing instruments over shared items -> score, confidence, conflict.
- `models`: latent Gaussian models over declared factors: declarations, kernels, the compiled design.
- `ratings`: the pairwise rating model, its posterior and comparison selection.
- `design`: a belief over units, what to measure next and when to stop, inference afterwards.
- `viz`: a belief's slice (a table of lines with intervals, and the observations) and its figures.

`stats` sits under the other five, and `models` under `ratings` (which is rebuilt on its Strategies); no other part
imports another. A boundary that is only
documented erodes one convenient import at a time, and each erosion makes a later split of the
package into separate distributions a refactor instead of a move.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import epistemetry

ROOT = Path(epistemetry.__file__).parent
PARTS = ("stats", "panel", "models", "ratings", "design", "viz")
# A part may import from itself, from these parts, and from the package root's private helpers.
ALLOWED = {
    "stats": set(),
    "panel": {"stats"},
    "models": {"stats"},
    "ratings": {"stats", "models"},
    "design": {"stats"},
    "viz": {"stats"},
}
# The package root's private helpers: array shapes for annotations, and value equality for records holding arrays.
ROOT_HELPERS = {"_shape", "_values"}


def _imported_epistemetry_modules(path: Path) -> set[str]:
    """Every `epistemetry...` module a file imports, at module level or inside a function."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] == "epistemetry":
                out.add(node.module)
        elif isinstance(node, ast.Import):
            out |= {a.name for a in node.names if a.name.split(".")[0] == "epistemetry"}
        elif isinstance(node, ast.ImportFrom) and node.level > 0:
            raise AssertionError(f"{path}: relative import; write the absolute module path")
    return out


def test_every_module_belongs_to_a_part() -> None:
    loose = sorted(p.name for p in ROOT.glob("*.py") if p.stem not in ROOT_HELPERS | {"__init__"})
    assert loose == []
    assert sorted(p.name for p in ROOT.iterdir() if p.is_dir() and p.name != "__pycache__") == sorted(PARTS)


def test_parts_import_only_what_the_layering_allows() -> None:
    bad = []
    for part in PARTS:
        for path in sorted((ROOT / part).glob("*.py")):
            for module in _imported_epistemetry_modules(path):
                names = module.split(".")
                if len(names) == 1:
                    bad.append(f"{part}/{path.name} imports the package root")
                elif names[1] in ROOT_HELPERS:
                    continue
                elif names[1] != part and names[1] not in ALLOWED[part]:
                    bad.append(f"{part}/{path.name} imports {module}")
    assert bad == []


def _scipy_after(statement: str) -> list[str]:
    out = subprocess.run([sys.executable, "-c", f"{statement}; import sys; "
                          "print(' '.join(m for m in sys.modules if m.startswith('scipy')))"],
                         capture_output=True, text=True, check=True)
    return out.stdout.split()


def test_the_numpy_only_parts_import_without_scipy() -> None:
    """`ratings` needs scipy (sparse Cholesky, L-BFGS-B); importing anything else must not load it.
    A command-line consumer imports `stats` on every command, where scipy would cost a second. `viz.mpl` needs the
    optional `viz` extra (matplotlib), and is the one module of `viz` left out."""
    modules = [f"epistemetry.{part}.{p.stem}" for part in ("stats", "panel", "design", "viz")
               for p in sorted((ROOT / part).glob("*.py")) if p.stem not in ("__init__", "mpl")]
    assert _scipy_after("import " + ", ".join(modules)) == []


def test_viz_imports_without_its_extra() -> None:
    """matplotlib and pyyaml are the `viz` extra's: importing the part, its verb included, loads neither, so the slice,
    the HTML page and the verb's flags work without them."""
    out = subprocess.run([sys.executable, "-c", "import epistemetry.viz, epistemetry.viz.cli, epistemetry.viz.spec; "
                          "import sys; print(' '.join(m for m in sys.modules if m.split('.')[0] in "
                          "('matplotlib', 'yaml')))"], capture_output=True, text=True, check=True)
    assert out.stdout.split() == []


def test_only_the_panel_sampler_needs_jax() -> None:
    """jax is the `jax` extra's, for `panel_fit.sample`: importing every other module, `panel_fit` itself included,
    loads none of it, so a consumer that never samples a panel's posterior need not install it (on a cluster, say)."""
    sampler = {"jax_nuts", "panel_density"}
    modules = [f"epistemetry.{part}.{p.stem}" for part in PARTS for p in sorted((ROOT / part).glob("*.py"))
               if p.stem not in ("__init__", "mpl", *sampler)]
    out = subprocess.run([sys.executable, "-c", "import " + ", ".join(modules) + "; import sys; "
                          "print(' '.join(m for m in sys.modules if m.split('.')[0] in ('jax', 'jaxlib')))"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.split() == []


def test_every_module_imports_without_the_shapecheck_extra() -> None:
    """jaxtyping and beartype are the `shapecheck` extra's: a module takes its shape annotations from `epistemetry._shape`,
    which stubs them without the extra, never from jaxtyping directly. Each module is imported with both blocked, as a
    consumer that installed only the package would."""
    sampler = {"jax_nuts", "panel_density"}
    modules = [f"epistemetry.{part}.{p.stem}" for part in PARTS for p in sorted((ROOT / part).glob("*.py"))
               if p.stem not in ("__init__", "mpl", *sampler)]
    block = ("import sys\n"
             "class Block:\n"
             "    def find_spec(self, name, path=None, target=None):\n"
             "        if name.split('.')[0] in ('jaxtyping', 'beartype'):\n"
             "            raise ImportError(name)\n"
             "sys.meta_path.insert(0, Block())\n")
    out = subprocess.run([sys.executable, "-c", block + "import " + ", ".join(modules)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
