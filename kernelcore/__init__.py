"""kernelcore -- measurement under disagreement and uncertainty, in four parts.

- ``kernelcore.stats``: shrinkage priors (penalized-complexity, beta pooling), the joint prior on variance shares,
  model checks (calibration, log score, stability across starts, PIT, grouped held-out folds), a no-U-turn sampler
  and its convergence diagnostics.
- ``kernelcore.panel``: many disagreeing instruments over the same items -> per item a score, a confidence and a
  conflict; and how many independent instruments a panel really has.
- ``kernelcore.ratings``: the joint pairwise rating model (items, judges, their offsets), its sampled posterior, and
  choosing the comparisons that most reduce a target's uncertainty.
- ``kernelcore.design``: sequential decisions -- a Gaussian belief over units read through declared measurements,
  the value of an action per unit cost, batches for parallel capacity, replayable stopping rules, recalibration
  from held-out errors, and honest inference beside adaptive decisions.

``stats`` sits under the other three, which never import each other (``tests/test_layout.py``). Only ``ratings``
needs scipy: importing any other part loads numpy alone. ``panel`` re-exports its public names
(``from kernelcore.panel import Consensus``); the other parts are imported by module
(``from kernelcore.ratings.pairwise import fit``, ``from kernelcore.design.decide import kg_star``).
"""
