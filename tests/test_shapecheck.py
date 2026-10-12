"""Is the shape checking actually ON? -- the test that stops the annotations being decoration.

jaxtyping annotations enforce nothing by themselves. Under `if TYPE_CHECKING` they enforce nothing
even WITH the import hook, because `Float` is unresolvable at runtime and beartype silently skips
it: measured, every violation below passes. So the enforcement needs its own test, and it must SKIP
rather than pass when the extra is absent.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import SHAPE_CHECKING_ACTIVE
from epistemetry.panel.redundancy import frame_gram

pytestmark = pytest.mark.skipif(
    not SHAPE_CHECKING_ACTIVE,
    reason="shape checking needs the optional extra: pip install -e '.[shapecheck]'",
)


def test_inconsistent_named_dimension_is_caught():
    """The feature plain annotations cannot express: `weights: 'F N'` must agree with
    `values: 'F N C'` on F. Both arguments are legal float arrays of legal rank -- only the
    CROSS-ARGUMENT consistency is wrong, which is the class of bug 81 hand-rolled shape checks in
    this package exist to catch."""
    with pytest.raises(Exception, match="(?i)typecheck|jaxtyping|shape"):
        frame_gram(np.zeros((3, 2, 4)), np.ones((5, 2)))


def test_wrong_rank_is_caught():
    with pytest.raises(Exception, match="(?i)typecheck|jaxtyping|shape"):
        frame_gram(np.zeros((3, 2, 4)), np.ones((3, 2, 4)))


def test_a_valid_call_is_untouched():
    K = frame_gram(np.zeros((3, 2, 4)), np.ones((3, 2)))
    assert K.shape == (3, 3)
