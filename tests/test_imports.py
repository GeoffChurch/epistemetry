"""The package, and its numpy-only modules, import without scipy: `pairwise` and `selection`,
which need it, are imported by name and never re-exported."""
import subprocess
import sys


def _scipy_after(statement: str) -> list[str]:
    out = subprocess.run([sys.executable, "-c", f"{statement}; import sys; "
                          "print(' '.join(m for m in sys.modules if m.startswith('scipy')))"],
                         capture_output=True, text=True, check=True)
    return out.stdout.split()


def test_the_package_priors_and_checks_import_without_scipy():
    assert _scipy_after("import kernelcore, kernelcore.priors, kernelcore.checks") == []


def test_the_scipy_modules_are_imported_by_name():
    import kernelcore
    from kernelcore.pairwise import fit
    assert "fit" not in kernelcore.__all__ and callable(fit)
