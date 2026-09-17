"""Marks `tests` as a package so `from tests._frozen import ...` resolves from the repo root.

Four test modules already used that form and the suite was green only because `python -m pytest`
puts the working directory on `sys.path`; the bare `pytest` console script does not, so CI failed on
its first run with `ModuleNotFoundError: No module named 'tests'`. With this file pytest's prepend
import mode walks up to the first directory WITHOUT an `__init__.py` -- the repo root -- and puts
that on the path instead, which makes the `tests.` prefix correct however the suite is invoked.
"""
