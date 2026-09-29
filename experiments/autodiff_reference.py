"""Writes tests/data/autodiff_gradient.json: the log posterior and its gradient at a fixed
point of a fixed small problem, computed by JAX's automatic differentiation from an independent
statement of the model (a dense design matrix, and no hand-derived gradient). The test
`test_the_gradient_equals_an_autodiff_reference` compares `Model.logp_grad` with it.

JAX is not a dependency; run this once, and again only if the model changes:

    uv run --no-project --with-editable '.[shapecheck,dev]' --with jax \\
        python experiments/autodiff_reference.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernelcore.pairwise import BIAS_SD, QUALITY_SPREAD_MODE  # noqa: E402
from kernelcore.priors import PC_RATE  # noqa: E402
from tests.pairwise_sim import reference_problem  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "autodiff_gradient.json"


def main() -> None:
    design, model, phi = reference_problem()
    S = design.n_inst
    J, y = jnp.asarray(design.J.toarray()), jnp.asarray(design.y)
    owners = [jnp.asarray(o) for _, _, o in design.blocks()]

    def logp(p: jnp.ndarray) -> jnp.ndarray:
        sq, u, z = jnp.exp(p[0]), p[1:1 + 4 * S], p[1 + 4 * S:]
        sig = jnp.exp(u).reshape(4, S)
        scale = jnp.concatenate([jnp.full(design.n_item, sq), jnp.full(2 * S, BIAS_SD),
                                 *(sig[k][owners[k]] for k in range(4))])
        eta = J @ (scale * z)
        return (jnp.sum(y * eta - jnp.logaddexp(0.0, eta)) - 0.5 * jnp.sum(z ** 2)
                + 2.0 * p[0] - sq / QUALITY_SPREAD_MODE
                + jnp.sum(jnp.log(PC_RATE) - PC_RATE * sig.ravel() + u))

    value, grad = jax.value_and_grad(logp)(jnp.asarray(phi))
    ours, our_grad = model.logp_grad(phi)
    assert abs(float(value) - ours) < 1e-9 * max(1.0, abs(ours))
    assert np.max(np.abs(np.asarray(grad) - our_grad)) < 1e-9 * max(1.0, np.max(np.abs(our_grad)))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"dim": model.dim, "phi": phi.tolist(), "logp": float(value),
                               "grad": np.asarray(grad).tolist()}, indent=1))
    print(f"wrote {OUT} (dim {model.dim}, logp {float(value):.6f})")


if __name__ == "__main__":
    main()
